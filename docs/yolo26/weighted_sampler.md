# WeightedSampler 数据采样策略

## 目标

针对 Crack 和 Spalling 样本数量较少、Water stain 数量过多的问题，在 YOLO 训练阶段提高少数类图片被采样的概率，缓解类别不平衡。

---

## 实现逻辑

### 1. 统计9个子组类别数量

根据已有的9-subgroup划分：

- small_Crack
- medium_Crack
- large_Crack
- small_Spalling
- medium_Spalling
- large_Spalling
- small_Water stain
- medium_Water stain
- large_Water stain

统计每个子组在训练集中的实例数量。

---

### 2. 计算子组权重

使用平方根倒数计算类别权重：

weight = 1 / sqrt(instance_count)

数量越少的类别，权重越高。

避免直接使用1/count导致少数类被过度采样。

---

### 3. 计算图片采样权重

WeightedSampler作用对象是图片，而不是实例。

对于每张训练图片：

- 找出图片中包含的所有病害子组；
- 获取对应子组权重；
- 使用其中最大权重作为该图片的采样权重。

例如：

图片包含：

Crack + Water stain

则：

image_weight = max(crack_weight, water_stain_weight)

保证包含少数类目标的图片更容易被采样。

---

### 4. 构建 WeightedRandomSampler

根据所有训练图片的 image_weight：

- 生成图片采样概率；
- 替代原来的随机shuffle；
- 训练过程中提高少数类图片出现频率。

---

## 注意事项

- 仅作用于 train 数据集，不影响 val/test。
- 采样单位为图片，不修改图片数量。
- 与 Instance Crop 数据增强可以组合使用。
- 如果增强后少数类数量已经明显增加，需要重新统计类别分布，避免过度采样。