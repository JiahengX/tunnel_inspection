# YOLO Detector 改动与消融实验计划

> 本文仅用于设计评审和后续实验规划。当前阶段不执行代码修改、文件迁移、目录重构、数据处理或训练实验。

## 1. 当前目标与约束

计划基于现有 `yolo_detector` 模块，对 YOLO26 进行面向隧道病害检测的改进。

当前主要检测类别：

- Crack
- Spalling
- Water stain

主要问题：

- 水管等深色背景结构容易被误识别为 Water stain；
- Crack 和小面积 Spalling 容易漏检；
- 不同病害的尺度和形态差异较大；
- Crack 具有明显的细长、弯曲结构。

方案遵循以下约束：

1. **单变量消融优先**：Baseline、Hard Negative、P2、ASPP、StripConv、Curriculum 等必须先分别实验，确认单项有效后再考虑组合；
2. **不预设胜者**：Hard Negative 与 Pipe auxiliary/distractor class 是两个独立实验，不提前认定哪一种更优；
3. **主要任务保持不变**：最终部署和主要指标仍只关注 Crack、Spalling、Water stain；
4. **最小改动**：复用现有训练、评估和数据准备入口，避免为每个实验复制训练脚本；
5. **配置驱动**：模型拓扑优先使用 model YAML 表达，自定义层采用明确、可验证的模块注册；
6. **按需创建**：只有开始实现某项实验时，才创建对应文件或目录，不为未来功能预建大量空目录和空文件；
7. **评估口径固定**：除被研究的单一变量外，数据划分、预训练权重、随机种子、训练轮次、输入尺寸、batch size 和评估参数保持一致。

---

## 2. Baseline 固化

任何改进实验开始前，先固化当前 Baseline。Baseline 应明确：

- 使用的预训练权重；
- 三类数据集及其 split 版本；
- 数据增强策略；
- 是否启用 weighted sampler；
- seed、imgsz、batch size、epochs；
- Ultralytics、PyTorch、CUDA 版本；
- 原生 YOLO 评估结果；
- 复用 Vision Pipeline 框去重/合并后的评估结果；
- bad case 输出规则。

Baseline 是后续所有单变量实验的统一对照组。不能一边更改数据、模型结构和采样方式，一边将结果归因于其中某一个模块。

---

## 3. 计划中的独立实验

### 3.1 Hard Negative（背景负样本实验）

目的：减少水管等背景结构被误识别为 Water stain。

定义：

- 加入包含水管、线缆、接缝、阴影等易混淆结构，但**没有任何目标病害框**的图片；
- 对应 YOLO 标签为空标签；
- 类别集合仍保持三类：Crack、Spalling、Water stain；
- 不把 pipe 标成第 4 类。

该实验只改变训练数据中的背景负样本组成，不同时引入 P2、ASPP、StripConv、Curriculum 或 Pipe 第四类。需要检查空标签格式、负样本比例及 train/val/test 泄漏，避免大量负样本压制正样本学习。

主要比较：

- Water stain 的 precision、recall、AP；
- 水管相关 FP 数量和比例；
- 三类总体 mAP；
- 其他类别是否因负样本比例变化而退化。

### 3.2 Pipe auxiliary/distractor class（第四类辅助干扰物实验）

目的：让模型在训练时显式学习 Pipe 与 Water stain 的类别边界。

定义：

- 将 pipe 标注为第 4 类；
- 训练类别为 Crack、Spalling、Water stain、Pipe；
- 最终部署输出过滤掉 Pipe；
- 主要评估仍只报告前三类指标，同时可额外记录 Pipe 指标用于诊断；
- 该实验需要独立的四类 dataset YAML、标签版本和模型输出头，不能与三类 Baseline 或 Hard Negative 结果混用。

Pipe 第四类与 Hard Negative 的监督信号不同：前者告诉模型“这里是 Pipe”，后者只告诉模型“这里不是三类病害”。两者必须作为独立消融实验，不混称为同一种 partial-set 方法，也不暂时判断哪一个一定更优。只有在各自单独验证后，才讨论是否需要组合。

### 3.3 P2 Detection Head

目的：增强小目标检测能力，主要针对小 Crack 和小面积 Spalling。

计划在 YOLO26 原有 P3/P4/P5 多尺度检测基础上增加 P2 高分辨率检测分支。该项属于 Neck/Head 拓扑修改，优先通过独立 model YAML 表达。

需要同时记录：

- 小目标 AP/recall 的变化；
- 参数量、FLOPs、显存和推理时延；
- 高分辨率特征是否引入更多背景 FP。

### 3.4 ASPP

目的：增强多尺度上下文信息，提高不同尺度病害的特征提取能力。

计划尝试 ASPP（Atrous Spatial Pyramid Pooling），以不同 dilation rate 的空洞卷积获得多尺度感受野后融合。ASPP 属于自定义模型模块，应单独验证放置位置、通道推导以及与 YOLO26 现有多尺度结构是否功能重复。

### 3.5 StripConv

目的：增强 Crack 这类细长目标的方向性特征提取能力。

第一阶段优先尝试结构和实现风险较低的长条卷积，例如 `1×k` 与 `k×1`。StripConv 应作为独立模型变体评估，不能与 ASPP 或 P2 同时首次引入。

### 3.6 Curriculum Learning

目的：让模型按照样本难度逐步学习，而不是从训练开始就完全随机混合所有样本。

难度可以基于以下因素定义：

- 类别；
- 目标尺寸；
- 遮挡、模糊等图像质量；
- 历史 loss 或误检/漏检情况；
- 人工定义的 easy/hard 标签。

Curriculum 属于训练调度策略，不等同于静态 weighted sampler。实现前需要明确难度定义、阶段切换规则及其与现有 sampler 的互斥或协作关系。单项实验时保持模型结构为 Baseline。

### 3.7 SnakeConv（后续高风险结构实验）

Dynamic Snake Convolution 等动态细长结构卷积可作为 StripConv 之后的候选实验。由于其自定义算子、训练稳定性、导出兼容性和部署成本更高，当前不优先创建相关代码或目录。

---

## 4. 单变量消融与推荐实施顺序

推荐顺序如下：

```text
Baseline 固化
  → Hard Negative
  → P2
  → ASPP
  → StripConv
  → Curriculum
  → Pipe 第四类 / SnakeConv
  → 已确认有效模块的组合实验
```

该顺序只是实验规划，**不代表现在开始执行**。Pipe 第四类与 SnakeConv 位于同一优先级阶段，但仍是两个互相独立的实验。

建议的第一轮实验矩阵：

| 实验 | 相对 Baseline 唯一变化 | 类别数 | 主要验证问题 |
|---|---|---:|---|
| Baseline | 无 | 3 | 建立稳定对照结果 |
| Hard Negative | 增加无病害框的干扰物图片 | 3 | 是否减少水管导致的 Water stain FP |
| P2 | 增加 P2 检测分支 | 3 | 是否改善小病害 recall/AP |
| ASPP | 加入 ASPP 模块 | 3 | 多尺度上下文是否有效 |
| StripConv | 加入长条卷积模块 | 3 | Crack 检测是否改善 |
| Curriculum | 改变训练样本调度 | 3 | 难样本学习是否改善且不损害整体指标 |
| Pipe auxiliary class | Pipe 作为第 4 类 | 4（主评估 3 类） | 显式类别监督是否减少混淆 |
| SnakeConv | 加入动态蛇形卷积 | 3 | 是否优于 StripConv 且部署成本可接受 |

组合实验只使用单项实验中已确认有效的模块，并继续保持可解释性。例如，先验证 `P2 + Hard Negative`，不直接一次叠加 P2、ASPP、StripConv、Curriculum 和 Pipe 第四类。

---

## 5. 实验元数据与可复现性

后续每个 run 都应保存一份**运行时解析后的实验快照**，至少包含：

- experiment config；
- model YAML；
- dataset YAML；
- dataset split 名称或版本，必要时附 split 文件校验值；
- git commit；
- Ultralytics、PyTorch、CUDA 及 Python 版本；
- pretrained weights 的路径、文件名，建议附校验值；
- seed；
- imgsz；
- batch size；
- epochs、optimizer、学习率及主要增强参数；
- 评估使用的 conf、NMS IoU、matching IoU 和后处理配置；
- 原生评估指标、Pipeline 后处理评估指标及各类别指标；
- 最佳 checkpoint 对应 epoch 和模型文件路径。

推荐每个 run 的产物结构如下。它是**运行时产物约定**，不是要求现在创建空目录：

```text
<run_dir>/
├── experiment.resolved.yaml  # 合并默认值和命令行覆盖后的完整配置
├── model.yaml                # 本次实际使用的模型结构快照
├── dataset.yaml              # 本次实际使用的数据配置快照
├── metadata.json             # git、依赖、CUDA、权重、seed 等环境元数据
├── metrics.json              # 机器可读指标
├── results.csv               # 逐 epoch 训练/验证结果（如训练框架生成）
├── weights/
└── badcases/                 # 仅在启用 bad-case 导出时生成
```

实验名称只用于阅读，不能代替上述元数据。恢复实验时不应依赖“记得当时用了什么参数”。

---

## 6. 当前真实项目结构

以下为制定本方案时与职责相关的现有结构；缓存文件和大规模数据内容省略：

```text
yolo_detector/
├── __init__.py
├── README.md
├── augmentation/
│   ├── __init__.py
│   ├── build_augmented_dataset.py
│   ├── crop_augmentation.py
│   ├── instance_crop.py
│   └── minority_mosaic.py
├── configs/
│   └── yolo.yaml
├── datasets/
│   ├── data.yaml
│   ├── original/
│   │   └── data.yaml
│   └── augmented/
├── outputs/
│   ├── results/
│   └── runs/
├── sampling/
│   ├── __init__.py
│   └── weighted_sampler.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── evaluate_pipeline.py
│   ├── predict.py
│   ├── prepare_dataset.py
│   ├── prepare_yolo_dataset.py
│   └── prepare_augmented.py
├── weights/
│   └── README.md
└── yolo/
    ├── __init__.py
    ├── detector.py
    ├── trainer.py
    ├── evaluator.py
    └── pipeline_evaluator.py
```

当前结构已经覆盖训练、预测、原生评估、Pipeline 后处理评估、数据增强和 weighted sampler。后续调整应围绕具体实验需求渐进进行，而不是一次性推倒重构。

---

## 7. 推荐文件结构（按需演进）

### 7.1 当前阶段建议存在

在 Baseline 固化和 Hard Negative 设计阶段，建议维持小而清晰的结构。下列树表示当前阶段应保留或在真正开始该阶段时整理出的职责边界；本文不执行这些迁移：

```text
yolo_detector/
├── __init__.py
├── README.md
├── configs/
│   ├── yolo.yaml                         # 当前兼容配置，迁移期间保留
│   ├── experiments/
│   │   ├── baseline.yaml                 # Baseline 实验配置
│   │   └── hard_negative.yaml            # 开始 Hard Negative 实验时创建
│   └── datasets/
│       ├── tunnel_3class.yaml            # 固化三类 dataset/split
│       └── tunnel_3class_hard_negative.yaml
│                                           # 真正准备好负样本数据后创建
├── augmentation/                         # 当前已有，暂不为重构而迁移
│   ├── build_augmented_dataset.py
│   ├── crop_augmentation.py
│   ├── instance_crop.py
│   └── minority_mosaic.py
├── sampling/
│   └── weighted_sampler.py               # 当前已有的静态采样实现
├── scripts/
│   ├── train.py                          # 所有实验复用同一训练入口
│   ├── evaluate.py                       # 原生 YOLO 评估
│   ├── evaluate_pipeline.py              # 框去重/合并后的评估
│   ├── predict.py
│   ├── prepare_yolo_dataset.py
│   ├── prepare_augmented.py
│   └── prepare_hard_negatives.py         # 开始 Hard Negative 数据准备时再创建
├── yolo/
│   ├── detector.py
│   ├── trainer.py
│   ├── evaluator.py
│   └── pipeline_evaluator.py
├── datasets/                             # 数据与 split，避免纳入实验代码层次
├── weights/
└── outputs/                              # run 目录按第 5 节保存完整元数据
```

说明：

- 当前已有文件先保持原位，避免只为目录美观进行大范围迁移；
- `configs/experiments/` 和 `configs/datasets/` 只在开始固化配置时创建；
- `prepare_hard_negatives.py` 只在 Hard Negative 数据规则确定后创建；
- 不需要为每个实验增加一个 `train_xxx.py`；统一由 `train.py` 读取实验配置；
- `prepare_dataset.py` 与 `prepare_yolo_dataset.py` 存在入口重叠，未来可在确认调用关系后保留一个主实现和一个兼容入口，但当前不删除。

### 7.2 后续实验需要时再创建

以下文件均不是当前阶段必需品。只有对应单项实验获准实施时才创建：

```text
yolo_detector/
├── configs/
│   ├── experiments/
│   │   ├── p2.yaml
│   │   ├── aspp.yaml
│   │   ├── stripconv.yaml
│   │   ├── curriculum.yaml
│   │   ├── pipe_auxiliary.yaml
│   │   └── snakeconv.yaml
│   ├── models/
│   │   ├── yolo26_p2.yaml
│   │   ├── yolo26_aspp.yaml
│   │   ├── yolo26_stripconv.yaml
│   │   └── yolo26_snakeconv.yaml
│   └── datasets/
│       └── tunnel_4class_pipe.yaml
├── models/
│   ├── registry.py                       # 首次引入自定义 Ultralytics 模块时创建
│   └── modules/
│       ├── aspp.py                       # ASPP 实验时创建
│       ├── strip_conv.py                 # StripConv 实验时创建
│       └── snake_conv.py                 # SnakeConv 实验时创建
└── sampling/
    └── curriculum.py                     # Curriculum 实验时创建
```

补充原则：

- P2 若能完全由 model YAML 表达，不创建额外 Python 模块；
- `models/registry.py` 只有在 ASPP、StripConv 或 SnakeConv 等自定义层需要接入 Ultralytics 模型解析时才有必要；
- Pipe 第四类只需要独立 experiment config、dataset YAML 和四类标签版本，不应为它复制一套训练器；
- Curriculum 若需要 epoch-aware 调度，可在现有 trainer 上增加最小扩展；确认复杂度前不预建完整 training 框架；
- 暂不创建 `backbones/`、`necks/`、`heads/`、`losses/`、`optimizers/`、`repositories/`、`services/` 等空目录；
- 单项有效前不创建大量组合 YAML。组合配置只记录已验证模块的明确组合。

---

## 8. 后续可能的职责整理（非当前执行项）

若实验数量增长、现有文件职责确实变得拥挤，再考虑渐进整理：

| 当前文件 | 后续可能的职责位置 | 触发条件 |
|---|---|---|
| `augmentation/*` | `data/augmentation/*` | 数据构建逻辑明显扩张时 |
| `sampling/weighted_sampler.py` | `training/sampling/weighted.py` | 出现多种训练调度策略时 |
| `yolo/trainer.py` | `training/trainer.py` | trainer 不再只是 YOLO 薄封装时 |
| `yolo/detector.py` | `inference/detector.py` | 推理模块出现独立配置/后处理职责时 |
| `yolo/evaluator.py` | `evaluation/evaluator.py` | 评估逻辑需要继续拆分时 |
| `yolo/pipeline_evaluator.py` | `evaluation/pipeline_evaluator.py` | 两类评估需要统一公共组件时 |

这不是立即迁移清单。只有能减少重复依赖或解决明确维护问题时才实施。

框合并/去重目前由 Vision Pipeline 使用，评估代码也需要复用同一语义。未来若出现反向依赖或重复实现，可将它提取为双方共同依赖的后处理模块；在动手前必须先检查调用方和测试，不能仅凭目录规划移动代码。

---

## 9. 实施前验收规则

每个单变量实验进入组合阶段前，至少满足：

1. 配置、数据版本和运行环境可复现；
2. 与同口径 Baseline 至少完成一次完整比较，重要结论建议使用多个 seed；
3. 同时报告总体指标、各类别指标和目标问题对应的专项指标；
4. 检查推理时延、显存、参数量及部署/导出兼容性；
5. 查看 bad cases，确认提升不是由阈值或评估口径变化造成；
6. 对无效或明显退化的模块停止组合，不因已经实现而默认保留。

在上述设计通过评审前，不开始代码、YAML、数据和目录层面的实施。
