# SAM1 Mask Decoder Fine-Tuning 计划

## 1. 项目目标

- 验证 SAM1 是否能够通过少量监督适配隧道病害任务
- 建立 Fine-Tuned SAM1 Baseline
- 分析裂缝、渗水、剥落等病害的提升情况
- 为后续 Defect Embedding、Cross Attention、高低频模块等改进方法提供对照基线

---

## 2. 实验流程

原始 SAM1 Checkpoint

↓

加载 SAM1

↓

冻结 Image Encoder

↓

冻结 Prompt Encoder

↓

冻结 Mask Decoder 原始参数，仅训练 Bottleneck Adapter

↓

使用 Train Split 训练

↓

使用 Val Split 验证

↓

保存最佳 Checkpoint

↓

Val Split 评估

↓

与原始 SAM1 Val Baseline 对比

---

## 3. 新增目录结构

新增如下目录：

sam_defect/

└── decoder_ft/

    ├── models/
    │
    │   ├── sam1_decoder_ft.py
    │   └── __init__.py
    │
    ├── scripts/
    │
    │   ├── train_decoder.py
    │   ├── eval_decoder.py
    │
    ├── modules/
    │
    │   ├── datasets.py
    │   ├── prompts.py
    │   ├── engine.py
    │   ├── utils.py
    │   ├── losses.py
    │   ├── metrics.py
    │   ├── checkpoint.py
    │   ├── visualization.py
    │   └── bottleneck_adapter.py
    │
    └── __init__.py

---

## 4. 微调策略

训练配置：

Image Encoder → 冻结

Prompt Encoder → 冻结

Mask Decoder 原始参数 → 冻结

Adapter 模块 → 训练

### 第一阶段：Bottleneck Adapter

目标：

在不破坏 SAM1 原始分割能力的前提下，验证少量参数微调是否能够适配隧道病害数据。

Adapter 插入位置：

- TwoWayTransformer 每个 Block 的 MLP 后
- 使用残差连接

结构：

x = x + Adapter(x)

Adapter:

- Linear(256 → 64)
- GELU
- Linear(64 → 256)

说明：

- Image Encoder 不参与训练
- Prompt Encoder 不参与训练
- Mask Decoder 原始权重保持冻结
- 仅训练 Adapter 参数

### 第二阶段：Frequency Adapter

目标：

针对裂缝、水渍、剥落等不同频率特征进行增强。

插入位置：

- Mask Decoder 接收 Image Embedding 后
- Output Upscaling 前

结构：

Image Feature
↓

High Frequency Branch

+

Low Frequency Branch

↓

Gate Fusion

↓

Output Upscaling

功能：

- High Frequency Branch：增强裂缝边缘与细长结构
- Low Frequency Branch：保留渗水、剥落等区域信息
- Gate Fusion：自动学习不同病害的融合比例

### 第三阶段：Defect Embedding Adapter（后续扩展）

可学习病害 Token：

- Crack Token
- Water Stain Token
- Spalling Token

训练目标：

增强 Decoder 对隧道病害语义的理解能力。

当前阶段暂不实现，仅作为后续研究方向。

训练开始时输出一次：

- 总参数量
- 可训练参数量
- 可训练参数占比

确认只有 Adapter 被训练。

---

## 5. 数据集

使用已有划分：

- `data/archive/splits/train.txt` 用于训练。
- `data/archive/splits/val.txt` 用于验证与当前阶段评估。
- `data/archive/splits/test.txt` 用于最终统一测试。

当前阶段只在 val 上评估 Fine-Tuned SAM1，不使用 test 调参或汇报阶段性结果。

---

## 6. Prompt 生成策略

Box Prompt 和 Point Prompt 均需要支持训练，并保持与原始 SAM1 Baseline 的 Prompt 生成逻辑一致。

### Box Prompt

根据 Ground Truth Mask 自动生成 Bounding Box。

每次训练样本包含：

- image
- instance_mask
- prompt
- target_mask

target_mask 为当前病害实例对应的二值 Mask。

要求：

* 找到所有前景像素
* 计算 xmin、ymin、xmax、ymax
* 加入轻微随机扰动
* 保证 Box 不超出图像边界

### Point Prompt

Point Prompt 作为与原始 SAM1 Baseline 对齐的补充训练方式。

要求：

* 根据 GT Mask 生成 Point Prompt
* 使用与原始 eval_sam1.py 相同的中心点生成逻辑
* 采用 Distance Transform 计算距离边界最远的前景点
* Point Label = 1
* 空 Mask 跳过


---

## 7. 损失函数设计

当前阶段按照单实例二值分割训练 SAM Decoder。

训练 Loss：

BCEWithLogitsLoss + DiceLoss

作用：

BCE：

* 像素级前景/背景监督

Dice：

* 缓解类别不平衡
* 提升细长裂缝分割效果

最终 Loss：

Loss = BCE + Dice

Dice Loss 实现在：

sam_defect/decoder_ft/modules/losses.py

注意：

当前阶段保持 SAM 原始 Promptable Segmentation 结构，不修改 Decoder 输出维度。所有病害统一视为前景（Defect），背景为 Background。训练完成后再按照病害类别分别统计评估指标。

---

## 8. 训练脚本

新增：

sam_defect/decoder_ft/scripts/train_decoder.py

train_decoder.py 只负责：

* 解析命令行参数
* 构建模型、Dataset、DataLoader、Loss、Optimizer
* 调用训练 / 验证 epoch
* 保存 best adapter checkpoint 和 last checkpoint

以下逻辑必须从 train_decoder.py 拆出去：

* Dataset 与 Labelme instance 读取 → modules/datasets.py
* Point / Box Prompt 生成 → modules/prompts.py
* 单个 epoch 的训练与验证循环 → modules/engine.py
* seed、device、split path 等工具函数 → modules/utils.py
* checkpoint 保存与恢复 → modules/checkpoint.py

支持参数：

* sam_checkpoint
* model_type
* train_dir
* val_dir
* output_dir
* prompt_type
* epochs
* batch_size
* learning_rate
* weight_decay
* num_workers
* amp
* device
* seed
* resume

推荐默认参数：

* model_type = vit_b
* epochs = 50
* batch_size = 1
* learning_rate = 1e-4
* weight_decay = 1e-4

训练要求：

* 支持 batch_size > 1
* 使用 collate_fn 保留不同尺寸样本
* 每个 batch 内将多张图像 pad 后 stack，进行真正 batched forward
* 训练 loss 在 SAM low-res logits 上计算，GT mask resize 到 256×256
* 支持 CUDA AMP
* 每个 epoch 内显示 tqdm 进度条
* 每个 epoch 保存 last_checkpoint.pt，用于断点恢复
* best_adapter.pt 只保存 Bottleneck Adapter 参数

---

## 9. Evaluation

新增独立评估脚本：

sam_defect/decoder_ft/scripts/eval_decoder.py

不修改原始 sam_defect/scripts/eval_sam1.py，避免影响已经完成的 SAM1 Baseline 评估流程。

eval_decoder.py 的评估逻辑必须与原始 SAM1 Baseline 完全一致，尤其要与 ~/tunnel_inspection/sam_defect/scripts/analyze_results.py 中的结果分析逻辑保持一致，保证 Fine-Tuned SAM1 与原始 SAM1 的结果可以直接对比。


eval_decoder.py 应尽可能复用 sam_defect/scripts/eval_sam1.py 中已有函数。

除加载 Fine-Tuned Decoder 外，不要重复实现评估逻辑。

1. 加载原始 SAM1
2. 加载 Fine-Tuned Decoder Checkpoint
3. 替换原始 Mask Decoder
4. 使用相同的 prompt 生成方式
5. 使用与原始 SAM1 Baseline 完全相同的 IoU、Dice、Precision、Recall 计算方式
6. 保持与 sam_defect/scripts/analyze_results.py 兼容的 results.csv、badcases.csv 字段格式
7. 输出 results.csv、badcases.csv 和可视化结果，字段命名与原始 SAM1 评估结果保持一致

当前阶段默认在 val split 上评估。

---

## 10. 需要完成的实验

### 消融实验

A0：

原始 SAM1 Baseline

A1：

SAM1 Decoder Full Fine-Tuning

A2：

SAM1 + Bottleneck Adapter

A3：

SAM1 + Frequency Adapter

A4：

SAM1 + Bottleneck Adapter + Frequency Adapter

分析目标：

- Adapter 是否优于全量微调
- 高频模块是否提升裂缝分割
- 高频模块是否改善边界质量
- 低频模块是否提升水渍与剥落区域分割
- 不同模块组合带来的收益

实验一：

SAM1 Decoder Fine-Tuning + Point Prompt

输出目录：

outputs/sam1_val_point_decoder_ft/

实验二：

SAM1 Decoder Fine-Tuning + Box Prompt

输出目录：

outputs/sam1_val_box_decoder_ft/

说明：

原始 SAM1 + Point Prompt 和 原始 SAM1 + Box Prompt 的 Baseline 结果已经完成，不需要在本计划中重复实现。

Fine-Tuned SAM1 的结果必须能够直接使用原始 sam_defect/scripts/analyze_results.py 进行分析和对比。

统计：

- IoU
- Dice
- Precision
- Recall

输出：

- 各病害类别统计结果
- Bad Cases
- 可视化结果

---

## 11. 开发要求

- 代码保持简洁、清晰、易维护
- 优先复用现有 SAM1 Baseline 代码
- 不要过度工程化
- 不要添加无意义的 print、测试代码或 demo 文件
- 仅实现当前实验所需功能
- 尽量减少对原始 SAM1 Baseline 的修改
- Codex 仅负责生成代码，不负责运行、调试和环境配置
- 优先实现 Bottleneck Adapter，再实现 Frequency Adapter
- 不要同时引入多个新模块进行联合训练
- 每新增一个模块必须保留独立消融实验
- 所有实验均保持与原始 SAM1 Baseline 可直接对比



## 当前开发阶段

当前仅实现：

Phase 1：Bottleneck Adapter

暂不实现：

- Frequency Adapter
- Defect Embedding Adapter

上述模块仅保留设计文档，
不得生成相关训练代码。

本阶段目标：

验证 SAM1 Mask Decoder 内插入
Bottleneck Adapter 后是否能够提升
Tunnel Defect Segmentation 性能。

完成以下内容：

- bottleneck_adapter.py
- sam1_decoder_ft.py
- datasets.py
- prompts.py
- engine.py
- utils.py
- checkpoint.py
- train_decoder.py
- eval_decoder.py

确认有效后再进入下一阶段。

重要：

当前阶段禁止实现：

- FFT
- DCT
- Frequency Adapter
- Defect Token
- Cross Attention
- LoRA
- Prompt Tuning

除 Bottleneck Adapter 外，
不得新增任何网络结构。

---

## Bottleneck Adapter 插入位置说明

当前 Bottleneck Adapter 插入在 SAM1 Mask Decoder 内部的 TwoWayTransformer 中。

整体结构：

```text
SAM1
├── Image Encoder              frozen
├── Prompt Encoder             frozen
└── Mask Decoder
    └── TwoWayTransformer
        ├── Block 0
        │   ├── self attention
        │   ├── token -> image cross attention
        │   ├── MLP
        │   ├── Bottleneck Adapter   ← 插入位置
        │   └── image -> token cross attention
        │
        └── Block 1
            ├── self attention
            ├── token -> image cross attention
            ├── MLP
            ├── Bottleneck Adapter   ← 插入位置
            └── image -> token cross attention
```

训练数据流：

```text
image
  ↓
SAM Image Encoder frozen
  ↓
image embedding
  ↓
point / box prompt → SAM Prompt Encoder frozen
  ↓
SAM Mask Decoder
  ↓
TwoWayTransformer
  ↓
for each TwoWayAttentionBlock:

queries
  ↓
self attention
  ↓
cross attention: token -> image
  ↓
MLP
  ↓
queries = queries + MLP(queries)
  ↓
queries = queries + BottleneckAdapter(queries)
  ↓
LayerNorm
  ↓
cross attention: image -> token
  ↓

mask logits
  ↓
loss
```

原始 SAM1 代码位置：

```text
sam1_origin/segment_anything/modeling/transformer.py
```

原始 `TwoWayAttentionBlock.forward()` 中 MLP 部分为：

```python
# MLP block
mlp_out = self.mlp(queries)
queries = queries + mlp_out
queries = self.norm3(queries)
```

Adapter 等价于插入在：

```text
queries = queries + mlp_out
```

之后，以及：

```text
queries = self.norm3(queries)
```

之前。

即逻辑变为：

```python
mlp_out = self.mlp(queries)
queries = queries + mlp_out
queries = queries + self.adapter(queries)
queries = self.norm3(queries)
```

实际实现位置：

```text
sam_defect/decoder_ft/modules/adapter/bottleneck_adapter.py
```

其中：

```python
class BottleneckAdapter(nn.Module):
    Linear(256 -> 64)
    GELU
    Linear(64 -> 256)
```

Adapter 注入函数：

```python
attach_bottleneck_adapters(mask_decoder)
```

注入逻辑：

```python
for layer in mask_decoder.transformer.layers:
    layer.adapter = BottleneckAdapter(...)
    layer.forward = MethodType(_forward_with_bottleneck_adapter, layer)
```

调用注入的位置：

```text
sam_defect/decoder_ft/models/sam1_decoder_ft.py
```

```python
attach_bottleneck_adapters(self.sam.mask_decoder)
```

注意：

- 不直接修改 `sam1_origin/`
- 原始 SAM1 Image Encoder 冻结
- 原始 SAM1 Prompt Encoder 冻结
- 原始 SAM1 Mask Decoder 参数冻结
- 仅 Bottleneck Adapter 参数参与训练
