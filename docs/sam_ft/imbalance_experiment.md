# 功能需求：支持类别不平衡训练

## 背景

当前数据类别分布：

* Water stain：711
* Crack：98
* Spalling：49

需要在现有训练代码中增加类别平衡相关功能，同时保证默认配置下的训练结果与当前代码完全一致。

---

# 功能1：WeightedRandomSampler

## 要求

1. 根据每个样本的类别计算采样权重：

```python
weight = 1.0 / class_count[class_name]
```

2. 新增命令行参数：

```bash
--use_weighted_sampler
```

默认值：

```python
False
```

3. 当开启时：

* train DataLoader 使用：

```python
torch.utils.data.WeightedRandomSampler
```

* 不使用：

```python
shuffle=True
```

4. validation DataLoader 保持不变。

5. 每个 epoch 统计并打印实际采样到的类别数量：

```text
Epoch 1:
Water stain: xxx
Crack: xxx
Spalling: xxx
```

---

# 功能2：Focal Loss

## 要求

1. 新增：

```python
BinaryFocalLoss
```

默认参数：

```python
alpha = 0.25
gamma = 2.0
```

2. 保留现有：

```python
BCEWithDiceLoss
```

3. 新增命令行参数：

```bash
--loss_type
```

支持：

```text
bce_dice
focal_dice
```

默认：

```text
bce_dice
```

4. 根据参数自动选择损失函数：

```python
if args.loss_type == "bce_dice":
    criterion = BCEWithDiceLoss()
elif args.loss_type == "focal_dice":
    criterion = FocalWithDiceLoss()
```

其中：

```python
FocalWithDiceLoss = BinaryFocalLoss + DiceLoss
```

---

# 兼容性要求

所有新增功能必须通过命令行参数控制。

默认配置：

```bash
--loss_type bce_dice
--use_weighted_sampler False
```

必须保证：

* 默认配置下训练结果与当前代码完全一致；
* 不破坏已有 checkpoint 的保存与恢复；
* 不影响已有实验的复现能力；
* 不修改现有训练流程和默认行为。
* 代码保持简洁，不要有无效的print和检查测试等
* 只生成代码，不负责运行
