# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

# 隧道检测任务提示处理器 - 方案一
# Task Prompt Processor for Tunnel Inspection

import torch
from torch import nn
from torch.nn import functional as F


class TaskPromptProcessor(nn.Module):
    """
    任务提示处理器 - 将隧道检测领域知识融入decoder

    编码隧道检测的领域特征（裂缝、渗水、剥落等），通过特征融合层
    将任务知识与图像特征结合，增强decoder对隧道缺陷的理解能力。
    """

    # 隧道检测任务词汇表（4类，从0开始）
    TASK_VOCAB = {
        "Crack": 0,         # 裂缝
        "Spalling": 1,      # 剥落/脱落
        "Water stain": 2,    # 渗水
        "exposed rebar": 3,  # 裸露钢筋
    }

    # 反向映射
    ID_TO_TASK = {v: k for k, v in TASK_VOCAB.items()}

    def __init__(
        self,
        embed_dim: int = 256,
        task_vocab_size: int = 5,
        fusion_num_heads: int = 8,
        dropout: float = 0.1,
        gate_init: float = 0.0,
    ):
        """
        Args:
            embed_dim: 嵌入维度
            task_vocab_size: 任务词汇表大小（病害类别数）
            fusion_num_heads: 融合层的注意力头数
            dropout: dropout比率
            gate_init: gate 的初始化值
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.task_vocab_size = 4  # 4类病害：Crack/Spalling/Water stain/exposed rebar
        self.fusion_num_heads = fusion_num_heads
        self.gate_init = gate_init

        # 任务嵌入层 - 将病害类别编码为向量
        self.task_embedding = nn.Embedding(self.task_vocab_size, embed_dim)

        # 任务特征投影层 - 将任务嵌入投影到与图像特征相同的维度
        self.task_proj = nn.Linear(embed_dim, embed_dim)

        # 特征融合层 - 使用多头注意力融合任务知识与图像特征
        self.fusion_attn = nn.MultiheadAttention(
            embed_dim,
            num_heads=fusion_num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(embed_dim)
        self.fusion_dropout = nn.Dropout(dropout)

        # 门控机制 - 控制任务知识注入的强度
        self.gate = nn.Parameter(torch.full((1,), gate_init))

        # 初始化任务嵌入
        self._init_task_embeddings()

    def _init_task_embeddings(self):
        """初始化任务嵌入，使用较小的值"""
        nn.init.normal_(self.task_embedding.weight, mean=0, std=0.02)

    def get_task_embedding(self, task_ids: torch.Tensor) -> torch.Tensor:
        """
        获取指定任务ID的嵌入向量

        Args:
            task_ids: 任务ID，shape [batch_size] 或 [batch_size, num_queries]

        Returns:
            task_emb: 任务嵌入，shape [batch_size, embed_dim] 或 [batch_size, num_queries, embed_dim]
        """
        if task_ids.dim() == 1:
            task_ids = task_ids.unsqueeze(-1)
        task_emb = self.task_embedding(task_ids)  # [B, N, D] or [B, D]
        return self.task_proj(task_emb)

    def forward(
        self,
        image_features: torch.Tensor,
        task_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        将任务知识融合到图像特征中

        Args:
            image_features: 图像特征，shape [B, C, H, W] 或 [B, seq_len, C]
            task_ids: 任务ID，shape [B] 或 [B, num_queries]

        Returns:
            enhanced_features: 融合后的特征，shape与输入image_features相同
        """
        # 获取任务嵌入
        task_emb = self.get_task_embedding(task_ids)  # [B, D] or [B, N, D]

        # 如果image_features是4D (B, C, H, W)，转换为3D (B, H*W, C)
        original_shape_4d = False
        if image_features.dim() == 4:
            b, c, h, w = image_features.shape
            image_features_3d = image_features.flatten(2).transpose(1, 2)  # [B, H*W, C]
            original_shape_4d = True
        else:
            b, seq_len, c = image_features.shape
            image_features_3d = image_features

        # 扩展任务嵌入以匹配序列长度
        if task_emb.dim() == 2:
            # task_emb: [B, D] -> [B, 1, D] -> [B, seq_len, D]
            task_emb = task_emb.unsqueeze(1).expand(-1, seq_len, -1)

        # 融合层：使用交叉注意力融合任务知识和图像特征
        # Query来自图像特征，Key/Value来自任务嵌入
        fused, _ = self.fusion_attn(
            query=image_features_3d,
            key=task_emb,
            value=task_emb,
        )
        fused = self.fusion_dropout(fused)
        fused = self.fusion_norm(image_features_3d + fused) 

        # 门控机制：控制融合强度
        gated_fused = torch.sigmoid(self.gate) * fused

        # 残差连接
        enhanced_features = image_features_3d + gated_fused

        # 转换回原始形状
        if original_shape_4d:
            enhanced_features = enhanced_features.transpose(1, 2).view(b, c, h, w)

        return enhanced_features

    @staticmethod
    def encode_text_labels(labels: list) -> list:
        """将文本标签转换为ID"""
        return [TaskPromptProcessor.TASK_VOCAB.get(label, 0) for label in labels]
        

class TaskPromptProcessorConfig:
    """任务提示处理器配置"""

    # 默认配置
    DEFAULT_EMBED_DIM = 256
    DEFAULT_TASK_VOCAB_SIZE = 4  # 4类病害
    DEFAULT_FUSION_NUM_HEADS = 8
    DEFAULT_DROPOUT = 0.1
    DEFAULT_GATE_INIT = 0.0

    @classmethod
    def from_dict(cls, config: dict) -> dict:
        """从字典创建配置"""
        return {
            "embed_dim": config.get("embed_dim", cls.DEFAULT_EMBED_DIM),
            "task_vocab_size": cls.DEFAULT_TASK_VOCAB_SIZE,  # 固定为4
            "fusion_num_heads": config.get("fusion_num_heads", cls.DEFAULT_FUSION_NUM_HEADS),
            "dropout": config.get("dropout", cls.DEFAULT_DROPOUT),
            "gate_init": config.get("gate_init", cls.DEFAULT_GATE_INIT),
        }
