# 实验：微调 Image Encoder 最后三层

## 实验目标

目前模型仅微调 **Mask Decoder 中的 Adapter**。

本实验希望在保持现有训练流程不变的基础上，新增对 **Image Encoder 最后三个 Transformer Block** 和 **Neck** 的微调，验证高层视觉语义微调是否能够进一步提升隧道病害分割性能。

---

# 微调策略

保持现有 Decoder Adapter 的训练方式不变。

新增训练：

- Image Encoder 最后 3 个 Transformer Block
- Image Encoder Neck

冻结：

- Patch Embedding
- Position Embedding
- Image Encoder 前面的所有 Transformer Block
- Prompt Encoder
- 其它所有保持冻结的 SAM 参数

最终训练的模块包括：

- image_encoder.blocks[-3]
- image_encoder.blocks[-2]
- image_encoder.blocks[-1]
- image_encoder.neck

---

# 学习率

学习率建议：

- Image Encoder 最后三层：1e-5
- Image Encoder Neck：1e-5

请使用 optimizer parameter groups，而不是所有参数共用同一个学习率。

---

# 代码实现要求

新增一个独立函数，例如：

```python
freeze_image_encoder_except_last_blocks(
    image_encoder,
    train_last_n=3,
    train_neck=True,
)
```

该函数负责：

1. 冻结整个 Image Encoder。
2. 解冻最后 3 个 Transformer Block。
3. 如果 train_neck=True，则解冻 Neck。
4. 不修改模型结构，仅控制 requires_grad。

---

# Optimizer

保持现有 Optimizer 的构建方式。

仅新增 Image Encoder 的参数组：

- Image Encoder 最后三层
- Image Encoder Neck

分别设置对应学习率。

不要影响其它已有训练逻辑。

---

# 验证

训练开始前，请打印所有可训练参数名称。

预期应包含：

- image_encoder.blocks.9.*
- image_encoder.blocks.10.*
- image_encoder.blocks.11.*
- image_encoder.neck.*

除此之外，不应该再有其它 Image Encoder 参数参与训练。

---

# 注意事项

- 不修改模型结构。
- 不修改前向传播流程。
- 不修改推理流程。
- 尽量减少对现有代码的改动，仅增加参数冻结逻辑和 Optimizer 参数组。
- 保证与当前训练代码兼容。
- 训练的监测要与decoder的训练逻辑一样，比如tensorboard的监测
- 其他逻辑和sam_defect/fine_tuning大致逻辑相同 然后生成一个同级文件夹叫encoder_ft
- 你只负责生成代码不负责运行