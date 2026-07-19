# 实验：微调 Image Encoder 高层 Block

## 实验目标

在保持 SAM1 原始 decoder 和 prompt encoder 冻结的前提下，只微调 Image Encoder 的高层 Transformer Block 与 Neck，验证高层视觉特征微调是否能提升隧道病害分割效果。

本阶段先不加入 BoundaryLoss、ROI BCE、clDice 或 data augmentation，只建立干净的 encoder fine-tuning baseline。

---

## 共同训练设置

两个实验都使用：

```text
prompt_type = box
loss_space = 1024
loss = BCE + InstanceDice
sam decoder = original SAM1 decoder, frozen
prompt encoder = frozen
image encoder neck = trainable
image encoder lr = 1e-5
weight_decay = 1e-4
```

说明：

- `loss_space=1024` 表示训练 loss 和训练过程中的 IoU/Dice 都在 SAM padded 1024 尺度上计算。
- BCE 使用普通前景/背景像素损失。
- Dice 使用 instance-level Dice，即每个 instance 单独计算 Dice 后再平均。
- 暂时不使用 BoundaryLoss，避免 encoder 特征一开始被边界约束过强地拉偏。

---

## 实验 A

微调 Image Encoder 最后 2 个 Transformer Block + Neck。

训练模块：

```text
image_encoder.blocks[-2]
image_encoder.blocks[-1]
image_encoder.neck
```

冻结模块：

```text
image_encoder.blocks[:-2]
patch_embed
pos_embed
prompt_encoder
mask_decoder
```

目的：

验证更保守的 encoder 微调是否能够在不破坏原始 SAM1 表征能力的情况下带来收益。

---

## 实验 B

微调 Image Encoder 最后 3 个 Transformer Block + Neck。

训练模块：

```text
image_encoder.blocks[-3]
image_encoder.blocks[-2]
image_encoder.blocks[-1]
image_encoder.neck
```

冻结模块：

```text
image_encoder.blocks[:-3]
patch_embed
pos_embed
prompt_encoder
mask_decoder
```

目的：

验证更大范围的高层视觉特征微调是否比实验 A 有更强的适配能力。

---

## 对照原则

实验 A 和实验 B 除 `train_last_n` 之外保持完全一致：

```text
Experiment A: train_last_n = 2
Experiment B: train_last_n = 3
```

如果实验 A 更好，说明 encoder 微调应尽量保守，避免破坏原始 SAM 表征。

如果实验 B 更好，说明隧道病害数据需要更多高层视觉特征适配。

---

## 代码要求

训练代码需要支持：

```text
--train_last_n 2 / 3
--loss_space 1024
--loss_type instance_bce_dice
```

训练开始前必须打印所有可训练参数名称。

实验 A 预期包含：

```text
image_encoder.blocks.10.*
image_encoder.blocks.11.*
image_encoder.neck.*
```

实验 B 预期包含：

```text
image_encoder.blocks.9.*
image_encoder.blocks.10.*
image_encoder.blocks.11.*
image_encoder.neck.*
```

除此之外，不应该再有其它 Image Encoder、Prompt Encoder 或 Mask Decoder 参数参与训练。

---

## 后续扩展

只有当 A/B 中至少一个实验稳定优于原始 SAM1 或接近 decoder-ft 最优结果时，再考虑：

```text
ROI Balanced BCE
clDice
BoundaryLoss
data augmentation
```

不要在第一版 encoder baseline 中混入这些变量。
