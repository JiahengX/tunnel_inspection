# Instance 级 Loss、指标与数据增强方案

## 1. 目标

当前微调结果的主要现象是：大面积 water stain 有提升，但 small crack、small spalling、small water stain 明显下降。

下一版训练目标是让模型更关注 **instance 级别的分割质量** 和 **细小病害的鲁棒性**。

主要改动：

- Dice loss 改成每个 instance 单独计算，然后再平均；
- 训练和验证阶段的 IoU / Dice 改成每个 instance 单独计算，然后再平均；
- 根据原始 SAM1 的 9 类评估结果加入 subgroup loss weight；
- BCE 使用前景权重：`pos_weight = 2.0`；
- 用 BoundaryLoss 替换当前的 MorphologyContourLoss；
- 启用在线数据增强。
- box prompt 默认使用标注的 exact bbox，不再默认使用 jittered box。

---

## 2. Instance 级指标

训练和验证阶段的 IoU / Dice 都需要改成 instance 级计算。

当前问题：

如果 IoU / Dice 在整个 batch 上统一统计，大面积 mask 会主导指标。比如一个大水渍预测得很好，就可能掩盖 small crack 预测很差的问题。

目标指标逻辑：

```text
for each instance i:
    iou_i = IoU(pred_i, target_i)
    dice_i = Dice(pred_i, target_i)

batch_iou = mean(iou_i)
batch_dice = mean(dice_i)
```

这个改动主要影响训练监控和 best checkpoint 的选择。它本身不会直接改变梯度更新，除非 loss 也同步改成 instance 级。

best checkpoint 仍然可以按照验证集 IoU 保存，但这里的验证集 IoU 必须是 instance 平均后的 IoU。

---

## 3. 最终 Loss 设计

采用每个 instance 单独计算 loss 的方式：

```text
loss_i =
    BCE_i(pos_weight = 2.0)
  + InstanceDice_i
  + boundary_loss_weight * BoundaryLoss_i

total_loss = mean(subgroup_weight_i * loss_i)
```

第一版推荐参数：

```text
pos_weight = 2.0
boundary_loss_weight = 0.05
```

这一版不使用 FocalLoss。

---

## 4. Instance Dice Loss

Dice loss 必须按单个 sample 计算：

```text
dice_i = (2 * intersection_i + eps) / (pred_sum_i + target_sum_i + eps)
dice_loss_i = 1 - dice_i
```

然后再乘以 subgroup weight，最后对 batch 求平均。

这样可以避免 large water stain 这类大 mask 在 loss 中压过 small crack 这类小 mask。

---

## 5. 带前景权重的 BCE

使用 `BCEWithLogitsLoss`，并设置：

```text
pos_weight = 2.0
```

目的：

- 提高漏检前景像素的惩罚；
- 提升 thin crack 和 small defect 的召回；
- 权重保持温和，避免 mask 过度膨胀。

如果发现 mask 变粗或者明显外扩，可以降低为：

```text
pos_weight = 1.5
```

如果 crack 召回仍然不足，可以尝试：

```text
pos_weight = 3.0
```

---

## 6. Boundary Loss

用 BoundaryLoss 替换当前的 MorphologyContourLoss。

BoundaryLoss 参考 Kervadec 等人在 "Boundary loss for highly unbalanced segmentation" 中提出的思路：

```text
Region Loss + alpha * Boundary Loss
```

在本项目中：

```text
Region Loss = BCE(pos_weight=2.0) + InstanceDiceLoss
alpha = 0.05
```

BoundaryLoss 需要基于 GT mask 的 signed distance map，按每个 instance 单独计算。

目的：

- 提升边界对齐能力；
- 帮助细小、细长结构；
- 降低大面积前景区域对训练目标的主导。

注意：

BoundaryLoss 不应该单独使用，它应该作为 BCE 和 Dice 之外的辅助项。

---

## 7. Subgroup Loss Weight

使用原始 SAM1 在 9 个 subgroup 上的评估结果作为 loss 权重来源。

核心思路：

如果原始 SAM1 在某个 subgroup 上 IoU 较低，说明这个 subgroup 本身更难，训练时应该给它稍微更高的 loss 权重。

9 个 subgroup：

```text
small_Crack
medium_Crack
large_Crack
small_Spalling
medium_Spalling
large_Spalling
small_Water stain
medium_Water stain
large_Water stain
```

推荐公式：

```text
weight = clamp((mean_iou / subgroup_iou) ** 0.5, 0.75, 2.0)
```

其中：

- `subgroup_iou` 来自 `eval_origin_sam1` 的 subgroup metrics；
- `mean_iou` 是 9 个 subgroup 的平均 IoU；
- `0.5` 用于平滑权重，避免过激；
- `0.75` 防止高表现 subgroup 被完全忽略；
- `2.0` 防止低表现 subgroup 过度主导训练。

权重按 instance 应用：

```text
weighted_loss_i = subgroup_weight_i * loss_i
```

---

## 8. 数据增强

训练时启用现有的 9-subgroup 在线增强逻辑。

第一版推荐参数：

```text
use_augmentation = true
warmup_aug_epochs = 5
small_crop_prob = 0.6
sample_weight_alpha = 0.5
max_sample_weight = 5.0
```

增强策略：

- warmup 阶段不使用随机增强；
- warmup 之后，对 small defect 使用 small-defect-aware crop；
- 使用 mild scale、horizontal flip 和 light rotation；
- 验证集和测试集不使用随机增强。

目的：

- 让 WeightedRandomSampler 重复采样到的样本不完全相同；
- 适度放大小病害，让模型更容易看到细节；
- 提升泛化能力，同时不改变验证集分布。

---

## 9. 推荐实验顺序

先只跑 decoder adapter，不要先微调 image encoder。

推荐顺序：

```text
Experiment A: (v2)
InstanceDice + BCE(pos_weight=2.0) + BoundaryLoss(0.05)

Experiment B:
InstanceDice + BCE(pos_weight=2.0) + BoundaryLoss(0.05) + subgroup loss weight

Experiment C:
在 Experiment B 的基础上启用 data augmentation

Experiment D:(v5)
只在 Block 1 结束后插入一个 block-end adapter，lr=5e-5

Experiment E:(v6)
只在 Block 0 结束后插入一个 block-end adapter，lr=5e-5

Experiment F:(v7)
只在 Block 1 结束后插入一个 block-end adapter，loss_space=1024

Experiment H:(v8)
只在 Block 1 结束后插入一个 block-end adapter，adapter_bottleneck_dim=16，loss_space=1024

Experiment J: (v9)
不插 transformer adapter，只训练 mask decoder 的输出头，loss_space=1024

Experiment I: (v10)
在 Experiment H 的结构基础上，只把 bce_pos_weight 调到 1.5

Experiment K:(v12)
在 Experiment H 的结构基础上，只加入 BoundaryLoss，boundary_loss_weight=0.01

Experiment G:(v13)
在 Experiment H 的结构基础上，启用修正版 data augmentation；增强后 box prompt 从增强后的 mask 重新计算

Experiment M:(v14)
在 Experiment H 的结构基础上，把全图 BCE 改为 ROI Balanced BCE

Experiment N:(v15)
在 Experiment M 的基础上加入 clDice，用于增强细长裂缝的中心线连续性，adapter_bottleneck_dim=32

Experiment F2:(v16)
在 Experiment F 的基础上，只把 adapter 从 Block 1 结束后改到 Block 0 结束后，其他条件保持与 v7 一致

Experiment H2:(v17)
在 Experiment H 的基础上，只把 adapter 从 Block 1 结束后改到 Block 0 结束后，其他条件保持与 v8 一致

Experiment K2:(v18)
在 Experiment K 的基础上，只把 adapter 从 Block 1 结束后改到 Block 0 结束后，其他条件保持与 v12 一致

Experiment K3:(v19)
在 Experiment K2 的基础上，把 adapter_bottleneck_dim 调到 32，并把 boundary_loss_weight 调到 0.05

Experiment L:(v11)
历史 data augmentation 实验；该实验曾在增强后沿用原始 bbox，结果不再作为后续主基线
```

Experiment D / E / F 是三卡并行的 adapter 位置和 loss 空间消融，目标是降低 adapter 存在感，并判断 1024 padded loss 是否能让训练目标更接近最终 eval。

Experiment H / J 继续围绕“降低对原始 SAM1 decoder 的破坏”做消融。H 进一步降低 adapter 容量；J 完全不改 TwoWayTransformer，只训练 mask decoder 后面的输出头。

Experiment H 在 48 epoch 时已经接近或超过 Experiment F，并且仍有上升趋势。为了节省实验时间，不继续补满 H 到 70 epoch，先把 H 的结构作为新的轻量基线。

Experiment I / K / G / M / N 以 Experiment H 的结构为基线，继续做轻量增益消融。每次只改一个因素，避免无法判断提升来自前景权重、边界约束、数据增强、ROI BCE 还是 clDice。

Experiment F2 / H2 / K2 / K3 重新检查 block-end adapter 插入位置。核心问题是确认 Block 0 和 Block 1 的差异是否会随 adapter 容量、loss_space=1024、BoundaryLoss 权重变化而反转。

I / K / G / M / N 使用 step learning rate：

```text
epoch 1-10: learning_rate = 1e-4
epoch 11-70: learning_rate = 5e-5
```

统一配置：

```text
adapter_position = block_end
loss = InstanceDice + BCE(pos_weight=1.0)
box prompt = exact bbox
no WeightedSampler
no subgroup loss weight
no BoundaryLoss
no data augmentation
```

差异配置：

```text
Experiment D: adapter_layers = 1, learning_rate = 5e-5
Experiment E: adapter_layers = 0, learning_rate = 5e-5
Experiment F: adapter_layers = 1, adapter_bottleneck_dim = 32, learning_rate = 5e-5, loss_space = 1024
Experiment H: adapter_layers = 1, adapter_bottleneck_dim = 16, learning_rate = 5e-5, loss_space = 1024
Experiment J: train_target = output_head, learning_rate = 5e-5, loss_space = 1024
Experiment I: same as H, bce_pos_weight = 1.5, lr_schedule = step
Experiment K: same as H, boundary_loss_weight = 0.01, lr_schedule = step
Experiment G: same as H, use_augmentation = true, warmup_aug_epochs = 5, small_crop_prob = 0.6, lr_schedule = step
Experiment M: same as H, bce_reduction = roi_balanced, roi_bce_padding = 16, bce_pos_weight = 1.0, lr_schedule = step
Experiment N: same as M, cldice_weight = 0.2, cldice_iterations = 10
Experiment F2: same as F, adapter_layers = 0
Experiment H2: same as H, adapter_layers = 0
Experiment K2: same as K, adapter_layers = 0
Experiment K3: same as K2, adapter_bottleneck_dim = 32, boundary_loss_weight = 0.05
Experiment L: historical augmentation run; not used as the clean augmentation baseline
```

代码层面需要支持：

```text
--adapter_layers
--loss_space 256 / 1024
--box_jitter
--bce_pos_weight
--boundary_loss_weight
--use_augmentation
--bce_reduction roi_balanced
--roi_bce_padding
--cldice_weight
--cldice_iterations
--lr_schedule step
--lr_decay_epoch
--lr_after_decay
```

其中 `--box_jitter` 只用于恢复旧的随机 box 逻辑；默认不传时使用 exact bbox。

train 和 eval 必须使用相同的 `adapter_position`、`adapter_layers` 和 `adapter_bottleneck_dim`。

1024 loss 逻辑：

```text
decoder logits: 256x256
-> bilinear upsample to 1024x1024 padded space
-> compare with 1024x1024 padded GT mask
```

这个设计更接近 SAM 官方 postprocess 的第一步：

```text
256 low-res mask -> 1024 padded mask -> crop padding -> original image size
```

输出头位置：

```text
MaskDecoder
├── TwoWayTransformer
├── output_upscaling
├── output_hypernetworks_mlps
└── iou_prediction_head
```

Experiment J 中的输出头主要指：

```text
output_upscaling
output_hypernetworks_mlps
```

这两部分位于 mask decoder 内部、TwoWayTransformer 后面，负责把 transformer 输出的 image feature 和 mask token 转成最终 low-res mask。

---

## 10. 预期观察信号

好的信号：

- small_Crack IoU / Dice 提升；
- small_Spalling 提升；
- small_Water stain 提升；
- large_Water stain 不明显下降；
- validation instance IoU 更接近最终 eval IoU。

坏的信号：

- crack mask 变得过粗；
- water stain mask 明显外扩；
- training IoU 上升但 eval IoU 仍然明显偏低；
- subgroup weight 导致少数类过拟合。

如果 mask 变得过粗：

```text
pos_weight: 2.0 -> 1.5
boundary_loss_weight: 0.05 -> 0.03
```

如果 small crack 召回仍然不足：

```text
pos_weight: 2.0 -> 3.0
boundary_loss_weight: keep 0.05
```

---

## 11. 总结

最终目标训练配置：

```text
total_loss = mean(
    subgroup_weight_i * (
        BCE_i(pos_weight=2.0)
      + InstanceDice_i
      + 0.05 * BoundaryLoss_i
    )
)
```

指标：

```text
validation_iou = mean(instance_iou_i)
validation_dice = mean(instance_dice_i)
```

训练设置：

```text
decoder adapter only
weighted sampler enabled
online augmentation enabled
encoder frozen
```
