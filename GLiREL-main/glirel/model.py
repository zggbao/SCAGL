import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from typing import List, Optional, Dict, Any
import yaml
import argparse
import random
import json
from tqdm import tqdm
from transformers import AutoModel, AutoConfig, PreTrainedModel, AutoTokenizer, PretrainedConfig
from transformers import DebertaV2Config  # <--- 【新增这行】
from .knowledge_loader import KnowledgeLoader


# 1. 辅助函数
def load_config_as_namespace(config_file):
    with open(config_file, 'r') as f:
        config_dict = yaml.safe_load(f)
    return argparse.Namespace(**config_dict)


class GLiRELOutput(dict):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.__dict__.update(kwargs)


# 2. 数据集类
class GLiRELDataset(Dataset):
    def __init__(self, data, tokenizer, relation_types=None):
        self.data = data
        self.tokenizer = tokenizer
        self.relation_types = relation_types if relation_types else []

    def __len__(self): return len(self.data)

    def __getitem__(self, idx): return self.data[idx]


def glirel_collate_fn(batch, tokenizer, all_candidate_labels=None, device='cpu'):
    texts = [" ".join(item['tokenized_text']) for item in batch]
    tokenized_inputs = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt",
                                 is_split_into_words=False)

    span_indices = []

    # 动态构建候选 Label 集合
    present_relations = set()
    for item in batch:
        for r in item['relations']:
            # 【优化】收集 Label 时也忽略 None
            if r['label'] != 'None':
                present_relations.add(r['label'])

    if all_candidate_labels:
        positives = list(present_relations)
        # 过滤掉 None，不让它进入负采样池
        negatives = [x for x in all_candidate_labels if x not in present_relations and x != 'None']

        target_size = 32
        num_to_sample = target_size - len(positives)
        if num_to_sample > 0 and len(negatives) > 0:
            sampled_negatives = random.sample(negatives, min(len(negatives), num_to_sample))
            candidate_labels = positives + sampled_negatives
        else:
            candidate_labels = positives + negatives
        random.shuffle(candidate_labels)
    else:
        candidate_labels = list(present_relations)
        if not candidate_labels: candidate_labels = ["Dummy"]  # 防止为空报错

    label_to_id = {label: i for i, label in enumerate(candidate_labels)}
    batch_size = len(batch)
    ground_truth = torch.zeros((batch_size, len(candidate_labels)))

    for i, item in enumerate(batch):
        # === 核心逻辑修改开始 ===
        # 1. 过滤掉 label 为 "None" 的关系
        valid_relations = [r for r in item['relations'] if r.get('label') != 'None']

        chosen_relation = None
        if len(valid_relations) > 0:
            # 2. 从有效关系中采样
            chosen_relation = random.choice(valid_relations)

            try:
                # 解析嵌套结构 (head -> position)
                if isinstance(chosen_relation['head'], dict):
                    head_pos = chosen_relation['head']['position']
                    tail_pos = chosen_relation['tail']['position']
                else:
                    # 兼容扁平结构
                    head_pos = chosen_relation['head']
                    tail_pos = chosen_relation['tail']

                label = chosen_relation['label']
            except Exception:
                head_pos = [0, 0]
                tail_pos = [1, 1]
                label = "None"

            if label in label_to_id:
                ground_truth[i, label_to_id[label]] = 1.0

        else:
            # 3. 如果没有有效关系 (全是 None 或为空)，则构造负样本
            # 随便指两个不同的位置，标签全为 0
            head_pos = [0, 0]
            tail_pos = [1, 1]
            # === 核心逻辑修改结束 ===

        # === 坐标映射 ===
        try:
            word_ids = tokenized_inputs.word_ids(batch_index=i)
        except:
            word_ids = [None] * len(tokenized_inputs['input_ids'][i])

        def map_span(word_span):
            ws, we = word_span
            ts, te = 0, 0
            found = False
            for idx, wid in enumerate(word_ids):
                if wid == ws and not found:
                    ts = idx
                    found = True
                if wid == we:
                    te = idx
            if not found: return [0, 0]
            return [ts, te]

        head_span_token = map_span(head_pos)
        tail_span_token = map_span(tail_pos)

        span_indices.append([head_span_token, tail_span_token])

    span_idx_tensor = torch.tensor(span_indices)

    return {
        "input_ids": tokenized_inputs["input_ids"],
        "attention_mask": tokenized_inputs["attention_mask"],
        "labels": candidate_labels,
        "rel_label": ground_truth,
        "span_idx": span_idx_tensor
    }


# 4. SCAGL V24 模型 (Entity Aware)
class GLiREL(PreTrainedModel):
    config_class = DebertaV2Config  # <--- 【新增这行，非常重要！】
    def __init__(self, config):
        if isinstance(config, argparse.Namespace):
            model_name = getattr(config, "model_name", "microsoft/deberta-v3-base")
            hf_config = AutoConfig.from_pretrained(model_name)
            super().__init__(hf_config)
            self.bert = AutoModel.from_pretrained(model_name)
        elif isinstance(config, PretrainedConfig):
            super().__init__(config)
            self.bert = AutoModel.from_config(config)
        else:
            raise ValueError("Config error")

        # 投影层：Hidden * 3 (Head + Tail + CLS) -> Hidden
        self.projection = nn.Linear(self.config.hidden_size * 3, self.config.hidden_size)
        self.label_projection = nn.Linear(self.config.hidden_size, self.config.hidden_size)

        self.logit_scale = nn.Parameter(torch.ones([]) * 2.6592)
        # 加载语义知识库 (V24 不需要硬编码路径，由外部传入或默认)
        try:
            self.knowledge_loader = KnowledgeLoader("data/relations_enriched.json")
        except:
            self.knowledge_loader = None  # 训练时如果用 P-code，可能不需要这个

        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')

    def load_tokenizer_internally(self):
        if not hasattr(self, 'tokenizer'):
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.config._name_or_path)
            except:
                self.tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")

    def _enrich_labels(self, labels: List[str]) -> List[str]:
        enriched = []
        for label in labels:
            # 如果是 P-code (如 P59)，尝试从 KnowledgeLoader 获取定义
            # 如果获取不到，就直接用 label 本身
            text = label
            if self.knowledge_loader:
                try:
                    info = self.knowledge_loader.get_semantic_info(label)
                    if info:
                        text = f"{info['name']} : {info['definition']}"
                except:
                    pass
            enriched.append(text)
        return enriched

    def forward(self, input_ids=None, attention_mask=None, labels=None, rel_label=None, span_idx=None, **kwargs):
        if isinstance(input_ids, dict):
            b = input_ids;
            input_ids = b.get("input_ids");
            attention_mask = b.get("attention_mask");
            labels = b.get("labels");
            rel_label = b.get("rel_label");
            span_idx = b.get("span_idx")
        if input_ids is None: input_ids = kwargs.get("input_ids"); attention_mask = kwargs.get("attention_mask")

        self.load_tokenizer_internally()
        device = input_ids.device

        # 1. BERT Encoder
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state

        # 2. V24 核心: Span Pooling
        cls_emb = last_hidden_state[:, 0, :]

        if span_idx is not None:
            # span_idx: [Batch, 2, 2] -> [Batch, Head/Tail, Start/End]
            # 这里简单取 Start Token 的 Embedding
            head_idx = span_idx[:, 0, 0]  # [Batch]
            tail_idx = span_idx[:, 1, 0]  # [Batch]

            # 扩展索引维度
            head_idx_expanded = head_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.config.hidden_size)
            tail_idx_expanded = tail_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.config.hidden_size)

            head_emb = torch.gather(last_hidden_state, 1, head_idx_expanded).squeeze(1)
            tail_emb = torch.gather(last_hidden_state, 1, tail_idx_expanded).squeeze(1)
        else:
            head_emb = cls_emb
            tail_emb = cls_emb

        # 3. 拼接 [Head, Tail, CLS]
        combined_emb = torch.cat([head_emb, tail_emb, cls_emb], dim=-1)

        # 4. 投影
        sent_emb = F.normalize(self.projection(combined_emb), p=2, dim=-1)

        # 5. Label Embedding
        if labels is not None and len(labels) > 0:
            enhanced_texts = self._enrich_labels(labels)
            l_in = self.tokenizer(enhanced_texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(
                device)
            l_out = self.bert(**l_in).last_hidden_state[:, 0, :]
            label_emb = F.normalize(self.label_projection(l_out), p=2, dim=-1)
        else:
            label_emb = torch.zeros((0, self.config.hidden_size)).to(device)

        # 6. Logits
        if label_emb.shape[0] > 0:
            logits = torch.matmul(sent_emb, label_emb.t()) * self.logit_scale.exp()
        else:
            logits = torch.zeros((sent_emb.shape[0], 0)).to(device)

        # 7. Loss
        loss = None
        if rel_label is not None:
            rel_label = rel_label.to(device)
            loss_bce = self.bce_loss(logits, rel_label.float()).mean()
            loss = loss_bce

        return GLiRELOutput(loss=loss, logits=logits)