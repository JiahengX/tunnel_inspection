# 推荐项目结构

project_root/
│
├── sam1_origin/                  # 原始 SAM1（不修改）
│
├── sam_defect/                   # 新框架
│
│   ├── configs/                  # 配置文件
│   │   ├── default.yaml
│   │   ├── full_model.yaml
│   │   ├── no_freq.yaml          # 关闭频域模块
│   │   ├── no_embedding.yaml     # 关闭 defect embedding
│   │   └── no_cross_attn.yaml
│   │
│   ├── datasets/
│   │   ├── defect_dataset.py
│   │   └── transforms.py
│   │
│   ├── modules/
│   │   │
│   │   ├── frequency/            # 高频低频模块
│   │   │   ├── fft_enhancer.py
│   │   │   ├── high_low_split.py
│   │   │   └── frequency_fusion.py
│   │   │
│   │   ├── embeddings/           # 病害 embedding
│   │   │   ├── defect_embeddings.py
│   │   │   └── embedding_generator.py
│   │   │
│   │   ├── attention/
│   │   │   ├── cross_attention.py
│   │   │   ├── multihead_cross_attention.py
│   │   │   └── gating.py
│   │   │
│   │   ├── fusion/
│   │   │   ├── feature_fusion.py
│   │   │   ├── residual_injector.py
│   │   │   └── feature_projector.py
│   │   │
│   │   ├── decoder/
│   │   │   ├── defect_mask_decoder.py
│   │   │   └── mask_heads.py
│   │   │
│   │   └── losses/
│   │       ├── dice_loss.py
│   │       ├── focal_loss.py
│   │       └── combined_loss.py
│   │
│   ├── models/
│   │   ├── sam_defect_model.py
│   │   ├── sam_encoder_wrapper.py
│   │   └── sam_decoder_wrapper.py
│   │
│   ├── trainers/
│   │   ├── trainer.py
│   │   ├── evaluator.py
│   │   └── metrics.py
│   │
│   ├── scripts/
│   │   ├── train.py
│   │   ├── eval.py
│   │   ├── infer.py
│   │   └── visualize_attention.py
│   │
│   └── experiments/
│       ├── exp_full_model/
│       ├── exp_no_freq/
│       ├── exp_no_cross_attn/
│       └── exp_no_embedding/
│
└── outputs/

---

# 整体模型思路

整体流程：

输入图像
↓
SAM Encoder 提取原始图像特征
↓
FFT 高频/低频增强
↓
生成频域特征
↓
Defect Embedding（四类病害 embedding）
↓
Cross Attention
↓
Task-aware 特征
↓
特征融合
↓
注入 SAM Decoder
↓
输出四类病害 mask

