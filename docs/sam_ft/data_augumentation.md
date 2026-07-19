# 基于 9 类子组的细小病害采样与在线增强方案

## 1. 实验目标

当前主要问题是：**细小病害分割效果不好**。

因此训练结构需要从原来的：

按病害类别采样：

* Crack
* Water stain
* Spalling

升级为：

按病害类别 × 病害尺寸采样：

* Small Crack
* Medium Crack
* Large Crack
* Small Water stain
* Medium Water stain
* Large Water stain
* Small Spalling
* Medium Spalling
* Large Spalling

核心思想：

**让模型更多看到细小病害，并且每次看到的小病害都经过不同增强，避免简单重复采样导致过拟合。**

---

## 2. 总体训练结构

整体流程：

Dataset
↓
统计每个病害实例的类别和面积
↓
按照类别内三分位数划分 small / medium / large
↓
得到 9 个子组标签
↓
按照 9 类重新划分 train / val / test
↓
根据 9 类频率计算 WeightedRandomSampler 权重
↓
训练时进行在线数据增强
↓
输入 SAM 训练

---

## 3. 9 类子组划分

原始病害类别：

* Crack
* Water stain
* Spalling

每个类别内部单独按照 mask 面积三分位数划分：

* Small
* Medium
* Large

例如：

Crack 类内部：

* 面积最小的 1/3 → Small Crack
* 中间的 1/3 → Medium Crack
* 面积最大的 1/3 → Large Crack

Water stain 和 Spalling 也分别独立做同样操作。

这样做比全数据集统一三分位数更合理，因为不同病害的天然面积分布不同。比如 crack 通常细长，leakage 可能面积更大，如果用全局三分位数，容易导致某些类别几乎都被划成 small 或 large。

---

## 4. 数据集划分方式

train / val / test 重新按照 9 类做分层划分。

目标是保证：

* train 中 9 类比例合理；
* val 中 9 类比例合理；
* test 中 9 类比例合理；
* 每个集合里都尽量包含 small / medium / large 的各类病害。

但是要注意一个关键点：

**同一张原图不能同时出现在 train、val、test 中。**

如果一张图有多个 instance，不能把其中一个 instance 放 train，另一个 instance 放 val。否则会造成数据泄漏。

推荐原则：

* 按 instance 统计 9 类标签；
* 但划分数据集时按 image 分组；
* 同一 image 下所有 instances 必须进入同一个 split。

如果一张图有多个病害实例，需要给这张图确定一个主标签。

推荐主标签规则：

1. 优先选择 small；
2. 如果没有 small，则选择 medium；
3. 如果没有 medium，则选择 large；
4. 如果有多个 small，则选择当前全数据集中最稀缺的那个 9 类标签。

---

## 5. 采样权重设计

根据 9 类样本数量自动计算权重。

对于第 `i` 个子组：

`group_weight_i = (total_count / group_count_i) ** alpha`

其中：

* `total_count`：训练集总样本数；
* `group_count_i`：第 i 个 9 类子组的样本数；
* `alpha`：控制采样强度。

推荐第一版：

* `alpha = 0.5`
* `max_weight = 5`

最终：

`group_weight_i = min((total_count / group_count_i) ** 0.5, 5)`

这样可以提高少数类和小病害的采样概率，但不会过度重复少数样本。

不建议第一版直接使用 `alpha = 1.0`，因为完整倒数加权可能导致极少数子组被过度采样，反而更容易过拟合。

---

## 6. WeightedRandomSampler 逻辑

每个训练 sample 都有一个 9 类标签，例如：

* Small Crack
* Medium Water stain
* Large Spalling

根据该 sample 所属 9 类，赋予对应采样权重。

例如：

Small Crack 数量少，则权重大。
Large Crack 数量多，则权重小。

训练时使用 `WeightedRandomSampler`，让少数 9 类子组更容易被抽到。

注意：

`WeightedRandomSampler` 只负责“更频繁抽到小病害或少数类”。

它不能解决重复样本问题。

因此必须配合在线数据增强。

---

## 7. 在线数据增强结构

本实验采用 **Warmup Augmentation** 策略。

前期先不使用随机增强，让模型先学习原始图像分布；后期再开启在线增强，提高模型对细小病害的泛化能力。

---

### 7.1 前期阶段

前 `warmup_aug_epochs` 个 epoch 不使用随机增强。

推荐设置：

* `warmup_aug_epochs =  `5`

这一阶段只做基础处理：

* resize / padding
* normalize
* to tensor

目的：

**让模型先熟悉原始隧道图像分布和原始病害尺度。**

---

### 7.2 后期阶段

从第 `warmup_aug_epochs + 1` 个 epoch 开始，开启在线数据增强。

数据增强仍然放在 `Dataset.__getitem__()` 中，根据当前 epoch 判断是否启用。

如果当前 epoch 小于等于 `warmup_aug_epochs`，则返回原始版本。

如果当前 epoch 大于 `warmup_aug_epochs`，则根据病害尺寸执行对应增强。

---

### 7.3 验证集和测试集

验证集和测试集不使用任何随机增强。

只做固定处理：

* resize / padding
* normalize
* to tensor

这样可以保证验证和测试结果稳定、可复现。

---

## 8. 针对 small defect 的增强

### 8.1 Small-defect-aware Crop

这是最重要的增强。

逻辑：

找到 small defect 的 mask 或 bbox
↓
以该病害中心为参考点
↓
随机裁剪局部区域
↓
resize 回 SAM 输入尺寸
↓
image 和 mask 同步变换

推荐参数：

* `small_crop_prob = 0.6`
* `small_crop_size_choices = [384, 512]`

不要一开始使用过小 crop，例如 256。因为过度放大会导致训练分布和验证分布差异过大。

---

### 8.2 Mild Random Scale

用于模拟不同拍摄距离，同时增强尺度鲁棒性。

推荐：

* small defect：`scale_range = [1.0, 1.25]`
* medium / large defect：`scale_range = [0.9, 1.1]`

不要一开始使用 `1.0 ~ 1.5`，否则 small defect 可能被放得过大。

---

### 8.3 Horizontal Flip

推荐使用。

参数：

* `p = 0.5`

裂缝、渗漏、剥落左右翻转后语义不变。

---

### 8.4 Light Rotation

推荐轻微旋转。

参数：

* `rotation_degree = [-5, 5]`

最多不要超过：

* `[-10, 10]`

---

### 8.5 Brightness / Contrast

第一版建议关闭。

因为你的数据集没有明显曝光变化，不需要为了增强而增强。

后续如果发现真实场景有光照变化，可以再加入轻微参数：

* `brightness_limit = 0.05`
* `contrast_limit = 0.05`
* `p = 0.2`

---

### 8.6 关键要求

image、mask、bbox 必须同步变换，否则数据集会出问题

---

## 9. medium / large defect 的增强

Medium 和 Large 不需要重点放大。

推荐只使用普通几何增强：

* Horizontal Flip
* Light Rotation
* Mild Random Scale
* 普通 Random Crop

不要对 medium / large 使用 small-defect-aware crop，否则可能破坏原始尺度分布。

---

## 10. 随机种子与复现

由于训练中使用 `WeightedRandomSampler` 和在线数据增强，需要固定随机种子，保证不同实验之间可以公平比较。

当前阶段建议使用**轻量复现模式**：

* 固定 Python random seed
* 固定 NumPy seed
* 固定 PyTorch seed
* 固定 CUDA seed
* 固定 DataLoader worker seed
* 给 DataLoader 传入固定的 `torch.Generator`
* 设置 `worker_init_fn`

暂时不强制开启：

* `torch.backends.cudnn.deterministic = True`
* `torch.backends.cudnn.benchmark = False`

原因是当前仍处于调参和实验阶段，强复现可能降低训练速度。

等最终方案确定后，再开启强复现设置，用于最终论文结果。


---

## 11. 最终结构总结

最终训练结构为：

按病害类别内部三分位数划分 small / medium / large
↓
形成 9 类子组
↓
按 image 分组进行 9 类分层 train / val / test 划分
↓
训练集内统计 9 类数量
↓
根据 9 类频率倒数的平滑形式计算 sample weight
↓
使用 WeightedRandomSampler 提高少数子组采样概率
↓
在 Dataset 中做在线数据增强
↓
small defect 使用 small-defect-aware crop + mild scale
↓
medium / large 使用普通几何增强
↓
输入 SAM 训练

核心原则：

**9 类采样解决“抽不到小病害”的问题。**

**在线增强解决“重复看到同一张图”的问题。**

**Small-defect-aware crop 解决“模型看不清小病害”的问题。**
