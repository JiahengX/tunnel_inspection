# YOLO26 Baseline 与 P2 检测头实验

## 1. 模型结构与目标

E0 Baseline 使用原始 YOLO26n 的 P3/P4/P5 三尺度检测，作为 P2 实验的对照。

E2 在 YOLO26n 的 P3/P4/P5 检测基础上增加 P2 高分辨率分支，以改善小 Crack 和小面积 Spalling 的检测。模型使用标准 Ultralytics 层，Detect 接收 P2/P3/P4/P5 四个尺度的特征。训练和评估类别为 Crack、Spalling、Water stain。

在输入为 `960 × 960` 时，四个 Detect 输入的形状分别为 `[B,32,240,240]`、`[B,64,120,120]`、`[B,128,60,60]` 和 `[B,256,30,30]`。

## 2. 训练配置

E0 Baseline 使用 `yolo_detector/configs/experiments/baseline.yaml`，默认输入尺寸为 960，运行目录为 `outputs/yolo/runs/baseline`。

E2 P2 的配置如下。

- 实验配置为 `yolo_detector/configs/experiments/p2.yaml`。
- 模型结构为 `yolo_detector/configs/models/yolo26_p2.yaml`。
- 训练使用 `data/derived/yolo/augmented/data.yaml` 和预训练权重 `checkpoints/weights/yolo26n.pt`。
- 默认训练 100 轮，batch size 为 16，输入尺寸为 960，运行目录为 `outputs/yolo/runs/p2`。

`p2_mapped.yaml` 复用相同模型、数据和训练设置，通过 `weight_mapping.layers` 指定主干和颈部层的映射，通过 `weight_mapping.detect` 按步幅指定 Detect 分支的映射。迁移在训练模型构建时完成，新层与不兼容张量保留初始化值。运行报告为 `outputs/yolo/runs/p2_mapped/weight_mapping.json`。

两个实验共用三分类增强数据。生成流程从 `data/current/data` 读取原始标注，按 `data/current/splits` 中的固定划分转换，再仅对训练集增强。生成命令见 [YOLO Detector](../../yolo_detector/README.md#prepare-the-dataset)。

从仓库根目录启动训练：

```bash
python yolo_detector/scripts/train.py
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped.yaml
```

## 3. 评估

记录 mAP50、mAP50-95、Precision、Recall 和各类别指标，重点检查小目标 AP/Recall、背景误检、显存和推理时延。比较已有模型结果时，使用相同的数据划分、输入尺寸和评估参数。

```bash
python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/p2_mapped/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml
```

## 4. 实验元数据与可复现性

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
├── weight_mapping.json       # 启用显式映射时记录迁移张量及跳过原因
├── metrics.json              # 机器可读指标
├── results.csv               # 逐 epoch 训练/验证结果（如训练框架生成）
├── weights/
└── badcases/                 # 仅在启用 bad-case 导出时生成
```

实验名称只用于阅读，不能代替上述元数据。恢复实验时不应依赖“记得当时用了什么参数”。

## 5. P2 + LFP

LFP 对每条侧向特征做单层 Haar 分解，用 LL 的通道均值和最大值生成空间注意力，对 LH、HL、HH 加权，再对幅值低于 0.5 的加权系数选用高斯滤波结果。空间注意力使用无偏置的 7×7 卷积。高斯核为 3×3，初始 sigma 为 1.0，边缘采用官方实现的复制填充。Haar 边界采用零填充。[论文 §3.1](https://arxiv.org/html/2508.06878#S3.SS1) · [官方源码](https://github.com/mengduann/NS-FPN/blob/main/model/NS_FPN.py)

论文的 NS-FPN 先用 1×1 卷积将侧向特征统一为 64 通道，再结合 SFS 做自顶向下融合。本实验直接对 YOLO26n 的四条原通道侧向特征做净化，保留现有 FPN/PAN 的上采样、拼接、C3k2 和 Detect。L14 的输出同时进入 L15 与 L31，Detect 的分类隐藏宽度保持 32 通道。[论文 §3](https://arxiv.org/html/2508.06878#S3) · [官方 `NS_FPN.forward`](https://github.com/mengduann/NS-FPN/blob/main/model/NS_FPN.py#L228-L262)

官方 `ConvDWT` 把高频按子带优先展开，`ConvIDWT` 直接以通道优先 reshape，多通道时两步的布局不同。项目实现保留 `B×C×3×H′×W′`，只在逐通道 Gaussian 卷积时临时展开，并用原布局恢复。奇数边在右侧和底部各补至偶数，IDWT 后裁回原尺寸，避免参考实现的插值改变小波系数。[官方 DWT 与 IDWT 源码](https://github.com/mengduann/NS-FPN/blob/main/model/NS_FPN.py#L24-L63)

### 完整层索引

下表使用 960×960 输入，形状省略 batch 维。

| 层 | 模块 | 输入 | 输出 C×H×W |
|---:|---|---|---|
| L0 | Conv | 图像 | 16×480×480 |
| L1 | Conv | L0 | 32×240×240 |
| L2 | C3k2 | L1 | 64×240×240 |
| L3 | Conv | L2 | 64×120×120 |
| L4 | C3k2 | L3 | 128×120×120 |
| L5 | Conv | L4 | 128×60×60 |
| L6 | C3k2 | L5 | 128×60×60 |
| L7 | Conv | L6 | 256×30×30 |
| L8 | C3k2 | L7 | 256×30×30 |
| L9 | SPPF | L8 | 256×30×30 |
| L10 | C2PSA | L9 | 256×30×30 |
| L11 | LFP | L2 | 64×240×240 |
| L12 | LFP | L4 | 128×120×120 |
| L13 | LFP | L6 | 128×60×60 |
| L14 | LFP | L10 | 256×30×30 |
| L15 | Upsample ×2 | L14 | 256×60×60 |
| L16 | Concat | L15、L13 | 384×60×60 |
| L17 | C3k2 | L16 | 128×60×60 |
| L18 | Upsample ×2 | L17 | 128×120×120 |
| L19 | Concat | L18、L12 | 256×120×120 |
| L20 | C3k2 | L19 | 64×120×120 |
| L21 | Upsample ×2 | L20 | 64×240×240 |
| L22 | Concat | L21、L11 | 128×240×240 |
| L23 | C3k2 | L22 | 32×240×240 |
| L24 | Conv | L23 | 32×120×120 |
| L25 | Concat | L24、L20 | 96×120×120 |
| L26 | C3k2 | L25 | 64×120×120 |
| L27 | Conv | L26 | 64×60×60 |
| L28 | Concat | L27、L17 | 192×60×60 |
| L29 | C3k2 | L28 | 128×60×60 |
| L30 | Conv | L29 | 128×30×30 |
| L31 | Concat | L30、L14 | 384×30×30 |
| L32 | C3k2 | L31 | 256×30×30 |
| L33 | Detect | L23、L26、L29、L32 | stride 4、8、16、32 |

### 权重迁移与复杂度

官方 YOLO26n 的层映射为 `0–10 → 0–10`、`11–16 → 15–20`、`17 → 27`、`19 → 29`、`20 → 30`、`22 → 32`。Detect 为 `23 → 33`，两套检测分支均按步幅将源索引 0、1、2 对应到目标索引 1、2、3。

迁移了 588 个目标张量，其中 468 个来自主干和颈部，Detect 回归分支 84 个、分类分支 36 个。322 个目标张量保留初始化，其中 202 个未配置映射、102 个形状不兼容、18 个属于不兼容 BN 的计数器。L11–L14 的 8 个参数张量全部独立初始化。

| 模型 | 参数量 | GFLOPs @ 960×960 |
|---|---:|---:|
| YOLO26n + P2 | 2,516,504 | 16.9596 |
| YOLO26n + P2 + LFP | 2,516,900 | 17.0769 |
| 增量 | 396 | 0.1173 |

GFLOPs 使用 PyTorch Profiler 对 batch=1 的完整 960×960 输入前向计数，覆盖卷积、矩阵乘法及 profiler 支持的逐元素算子。Ultralytics 默认 `get_flops` 使用 THOP 和步幅外推，本模型在该口径下为 16.8890 GFLOPs。

Ultralytics 8.4.101 下验证了小波重建、PyWavelets 子带对照、CPU AMP、四层 LFP 梯度、960×960 四尺度前向、检查点重载和训练初始化后的官方权重一致性。本地没有 CUDA 设备，CUDA AMP 测试跳过。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_lfp.yaml

python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/p2_lfp/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml \
  --split val
```

## 6. Baseline + LFP

`baseline_lfp.yaml` 以官方 YOLO26n 三尺度模型为底图，在 L4、L6、L10 通向 Neck 的支路上各加入一个独立 LFP。L13 同时供 FPN 上采样和 PAN 的 P5 拼接使用。现有 Haar 分解、gate 0.5 和可学习的初始 sigma 1.0 原样复用。Detect 的两套分类分支保持 64 通道中间宽度。

### Baseline + LFP 层索引

下表使用 960×960 输入，形状省略 batch 维。

| 层 | 模块 | 输入 | 输出 C×H×W |
|---:|---|---|---|
| L0 | Conv | 图像 | 16×480×480 |
| L1 | Conv | L0 | 32×240×240 |
| L2 | C3k2 | L1 | 64×240×240 |
| L3 | Conv | L2 | 64×120×120 |
| L4 | C3k2 | L3 | 128×120×120 |
| L5 | Conv | L4 | 128×60×60 |
| L6 | C3k2 | L5 | 128×60×60 |
| L7 | Conv | L6 | 256×30×30 |
| L8 | C3k2 | L7 | 256×30×30 |
| L9 | SPPF | L8 | 256×30×30 |
| L10 | C2PSA | L9 | 256×30×30 |
| L11 | LFP | L4 | 128×120×120 |
| L12 | LFP | L6 | 128×60×60 |
| L13 | LFP | L10 | 256×30×30 |
| L14 | Upsample ×2 | L13 | 256×60×60 |
| L15 | Concat | L14、L12 | 384×60×60 |
| L16 | C3k2 | L15 | 128×60×60 |
| L17 | Upsample ×2 | L16 | 128×120×120 |
| L18 | Concat | L17、L11 | 256×120×120 |
| L19 | C3k2 | L18 | 64×120×120 |
| L20 | Conv | L19 | 64×60×60 |
| L21 | Concat | L20、L16 | 192×60×60 |
| L22 | C3k2 | L21 | 128×60×60 |
| L23 | Conv | L22 | 128×30×30 |
| L24 | Concat | L23、L13 | 384×30×30 |
| L25 | C3k2 | L24 | 256×30×30 |
| L26 | Detect | L19、L22、L25 | stride 8、16、32 |

### Baseline 默认加载对照

映射使用官方 `yolo26n.pt`。L0–L10 原位对应，L11–L22 对应 L14–L25，Detect 从 L23 对应 L26。One-to-many 和 one-to-one 都按 P3、P4、P5 原位对应。588 个目标张量逐项与源权重一致，包括 468 个主干和颈部张量、84 个回归分支张量及 36 个分类分支张量。126 个目标张量保留初始化，其中 102 个形状不兼容、18 个属于宽度不同的分类 BN 计数器，6 个属于新 LFP。

| Ultralytics | Baseline 默认加载宽度 | 默认加载与官方权重一致的张量 | 两种加载共同继承且数值一致 |
|---|---:|---:|---:|
| 8.4.101 | 64 | 606 | 588 |
| 8.4.230 | 80 | 696 | 588 |

8.4.101 默认加载额外复制 18 个分类 BN 计数器。这份 checkpoint 中这些计数器均为 0，与显式映射保留的初始值相同。对齐层名后，实际数值差异集中在 24 个重新初始化的分类卷积权重，涉及隐藏层和输出层。在 8.4.230 中，默认加载将三分类 Baseline 的隐藏宽度扩为 80，以复用更多 COCO 分类参数。显式映射在两个版本均保持 64 通道。

| 8.4.101 模型 | 参数量 | GFLOPs @ 960×960 |
|---|---:|---:|
| 三分类 Baseline | 2,504,970 | 13.2747 |
| Baseline + LFP | 2,505,267 | 13.3219 |
| 增量 | 297 | 0.0472 |

GFLOPs 来自 PyTorch Profiler 对单张 960×960 输入的完整前向，覆盖 profiler 支持的逐元素算子、卷积与矩阵乘法。Ultralytics 的默认 THOP 口径下，Baseline + LFP 为 12.9924 GFLOPs。

实验沿用 Baseline 数据和训练参数，显式设置 `seed=0` 和 `deterministic=true`。首次运行写入 `outputs/yolo/runs/baseline_lfp`，同名目录已存在时会另建目录。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/baseline_lfp.yaml
```

## 7. Baseline + SFS 与 Baseline + LFP + SFS

两个实验使用官方三尺度 YOLO26n 的 Backbone、PAN 和 Detect。SFS 替换两处 FPN 的上采样加拼接，后续 C3k2 输出宽度保持原配置。第一条路径使用 P4 作 Query、P5 作 Key/Value，第二条路径使用 P3 作 Query、经前一级 SFS 和 C3k2 融合的 P4 作 Key/Value。联合实验的三个侧向 LFP 保留原有设置，净化后的 P5 同时供第一处 SFS 和 PAN 的 P5 拼接。[论文 §3.2](https://arxiv.org/html/2508.06878#S3.SS2) · [官方 NS-FPN 接线](https://github.com/mengduann/NS-FPN/blob/main/model/NS_FPN.py#L228-L247)

### SFS 内部计算

1. 第一处 SFS 将 256 通道的 Key/Value 用 1×1 卷积投影为 128 通道。第二处的两路均为 128 通道。Query 与 Key 分别经 3×3 Conv、BN、ReLU，展平并各自做 LayerNorm。
2. 默认使用 8 heads、每 head 4 个采样点、1 个 Key 特征层。固定 buffer 依据 head 相位和半径 (1+k) 生成螺旋，叠加初始为 0 的可训练 `shared_offsets_residual`。同一 head 的偏移由所有 Query 共享。
3. 以 Query 像素中心 `((x+0.5)/Wq, (y+0.5)/Hq)` 为参考，偏移的 x、y 分量分别除以 Key 的宽、高。Query 的线性层生成逐采样点权重，在每个 head 内做 Softmax。
4. Key 经 Value Projection。按 head 使用双线性 `grid_sample`，采用零填充、`align_corners=False`。对各采样值加权求和，再经 Output Projection 得到 `attn`。最终采用官方源码的 `query + query * attn`，做 LayerNorm 后恢复空间形状。

论文公式 (10) 写成残差加法，公开实现使用乘法调制后残差相加，本项目沿用公开实现。项目使用单层 PyTorch 采样，默认按 1024 个 Query 分块，训练时对超出一块的采样中间值做反向重算。AMP 下坐标、权重归一化和采样使用 FP32。采样参考文件注明 Deformable DETR 的 SenseTime 2020 版权与 Apache-2.0 许可，项目模块保留该声明和 NS-FPN 引用。[官方 SFS 模块](https://github.com/mengduann/NS-FPN/blob/main/model/diff_cross_attns.py) · [官方注意力](https://github.com/mengduann/NS-FPN/blob/main/SFS_MSDeformAttn/ops/modules/ms_deform_attn.py) · [官方采样参考](https://github.com/mengduann/NS-FPN/blob/main/SFS_MSDeformAttn/ops/functions/ms_deform_attn_func.py) · [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)

YAML 的 SFS 输入顺序为 `[Key/Value, Query]`，输出继承 Query 宽度。注册器在 SFS 配置中复用 Ultralytics 原生多输入通道分支，并按当前 scale 将 YAML 名义通道转换为实际通道。使用项目 CLI 加载配置。

### 两组完整层索引

形状为 960×960 输入下的 C×H×W。SFS 行的输入顺序为 Key/Value、Query。

| 模块 | SFS 层 | SFS 输入 | LFP + SFS 层 | LFP + SFS 输入 | 输出 |
|---|---:|---|---:|---|---|
| Conv | 0 | 图像 | 0 | 图像 | 16×480×480 |
| Conv | 1 | 0 | 1 | 0 | 32×240×240 |
| C3k2 | 2 | 1 | 2 | 1 | 64×240×240 |
| Conv | 3 | 2 | 3 | 2 | 64×120×120 |
| C3k2 | 4 | 3 | 4 | 3 | 128×120×120 |
| Conv | 5 | 4 | 5 | 4 | 128×60×60 |
| C3k2 | 6 | 5 | 6 | 5 | 128×60×60 |
| Conv | 7 | 6 | 7 | 6 | 256×30×30 |
| C3k2 | 8 | 7 | 8 | 7 | 256×30×30 |
| SPPF | 9 | 8 | 9 | 8 | 256×30×30 |
| C2PSA | 10 | 9 | 10 | 9 | 256×30×30 |
| LFP | — | — | 11 | 4 | 128×120×120 |
| LFP | — | — | 12 | 6 | 128×60×60 |
| LFP | — | — | 13 | 10 | 256×30×30 |
| SFS | 11 | 10、6 | 14 | 13、12 | 128×60×60 |
| C3k2 | 12 | 11 | 15 | 14 | 128×60×60 |
| SFS | 13 | 12、4 | 16 | 15、11 | 128×120×120 |
| C3k2 | 14 | 13 | 17 | 16 | 64×120×120 |
| Conv | 15 | 14 | 18 | 17 | 64×60×60 |
| Concat | 16 | 15、12 | 19 | 18、15 | 192×60×60 |
| C3k2 | 17 | 16 | 20 | 19 | 128×60×60 |
| Conv | 18 | 17 | 21 | 20 | 128×30×30 |
| Concat | 19 | 18、10 | 22 | 21、13 | 384×30×30 |
| C3k2 | 20 | 19 | 23 | 22 | 256×30×30 |
| Detect | 21 | 14、17、20 | 24 | 17、20、23 | stride 8、16、32 |

### 权重迁移、复杂度与测试

两组使用同一个官方 `checkpoints/weights/yolo26n.pt`。共享的 Backbone 原位映射。源 L13、L16–L22 对应 SFS 模型的 L12、L14–L20，并对应联合模型的 L15、L17–L23。源 Detect L23 对应 L21 或 L24，P3–P5 在两套头内按原分支索引迁移。两组均迁移 586 个张量，其中参数 298 个、缓冲区 288 个。源 L13、L16 的 `cv1.conv.weight` 因输入通道分别由 384、256 变为 128 而跳过。两个新 SFS 及其投影独立初始化。

| 模型 | 迁移 / 目标张量 | 参数量 | Profiler GFLOPs | 补计采样运算的 GFLOPs |
|---|---:|---:|---:|---:|
| 三分类 Baseline | — | 2,504,970 | 13.2747 | 13.2747 |
| Baseline + LFP | 588 / 714 | 2,505,267 | 13.3219 | 13.3219 |
| Baseline + SFS | 586 / 765 | 3,164,106 | 20.3971 | 20.4685 |
| Baseline + LFP + SFS | 586 / 771 | 3,164,403 | 20.4443 | 20.5157 |

GFLOPs 使用 8.4.101、batch=1、完整 960×960 前向记录。补计值在 profiler 结果上为每个采样标量加 7 次双线性运算，并为每个四点加权和加 3 次归约加法，未计插值系数构造。两个 SFS 在 batch=16 下若不分块，P4、P3 单处 FP32 采样值张量分别为 112.5、450 MiB。1024 Query 分块把单个采样值张量上限降为 32 MiB，单块网格上限 4 MiB。加权乘积可能再占同样的 32 MiB。数值是张量容量估算，GPU 总峰值还包含激活、分块输出、梯度和框架工作区。

Ultralytics 8.4.101 下 39 项测试通过，覆盖非方形采样图、点权重与坐标梯度、CPU BF16 AMP、两组的 960×960 前向、整网反传、官方权重初始化和 Checkpoint 重载。另用临时数据验证了 Eval 和 Recall Sweep。直接调用官方 PyTorch 采样参考做 FP64 对照，输出最大绝对误差为 0，坐标、偏移等梯度的最大绝对误差为 2.84×10⁻¹⁴。两项 CUDA AMP 测试因本机无 CUDA 跳过。CUDA 的 `grid_sample` 反向可能存在 PyTorch 算子级非确定性，实验仍保留 Baseline 的 `deterministic=true`。

### AutoDL 命令

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/baseline_sfs.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/baseline_lfp_sfs.yaml

python yolo_detector/scripts/evaluate.py --model outputs/yolo/runs/baseline_sfs/weights/best.pt --split val
python yolo_detector/scripts/evaluate.py --model outputs/yolo/runs/baseline_lfp_sfs/weights/best.pt --split val

python yolo_detector/scripts/eval_conf_sweep.py \
  --model baseline baseline/weights/best.pt \
  --model baseline_lfp baseline_lfp/weights/best.pt \
  --model baseline_sfs baseline_sfs/weights/best.pt \
  --model baseline_lfp_sfs baseline_lfp_sfs/weights/best.pt
```

## 8. Snake-SFS

`baseline_snake_sfs` 和 `baseline_lfp_snake_sfs` 沿用对应 SFS 实验的三尺度接线、通道、训练参数和官方权重映射。两处 FPN 融合使用 `SnakeSFS`，原实验配置和 checkpoint 继续通过 `SFS` 复现。现有 Query、Key/Value、逐点 Softmax、输出投影和融合公式与两种采样方式共用。蛇形路径采用 DSConv 从中心向两侧累积有界位移的规则。[DSConv 论文 §3.1](https://openaccess.thecvf.com/content/ICCV2023/html/Qi_Dynamic_Snake_Convolution_Based_on_Topological_Geometric_Constraints_for_Tubular_ICCV_2023_paper.html)

### 坐标与张量

每个 head 有单位切向量 `t=(cos θ, sin θ)` 和法向量 `n=(-sin θ, cos θ)`，默认角度按 `0°, 45°, 90°, 135°` 循环。Query 展平为 `B×Q×C`。零初始化的线性层为每个 Query 和 head 独立预测 `P−1` 条边的法向步长，输出为 `B×Q×heads×(P−1)`。Tanh 将每步限制在 ±`max_step_offset`。从固定中心分别向左、右累积，得到 `B×Q×heads×P` 的法向位移。

将位移加到等距直线上的各点，形成 `B×Q×heads×P×2` 的 Key 像素偏移。x、y 分别除以 Key 宽和高，再加归一化的 Query 像素中心。双线性采样和越界零填充沿用 SFS。中心点始终锚定，切向间距固定，法向相邻步长有界。采样的加权结果恢复为 `B×Q×C`，输出恢复为 `B×C×Hq×Wq`。默认 5 点使中心两侧各有两个点。偶数配置以 `(P−1)//2` 为锚，保留中心实采样点。

![八个 Head 的零偏移和合成 Query 轨迹](figures/snake_sfs_trajectories.png)

图中的两条彩线来自两个合成 Query 与手动设置的预测器权重，用于检查方向、中心锚和累积规则。

| YAML 参数顺序 | 默认值或用法 |
|---|---|
| `query_channels, key_channels` | 名义通道，加载时按模型 width scale 转换 |
| `n_heads` | 8，必须整除实际 Query 通道 |
| `n_points` | 5，最少 3 |
| `directions` | `[0,45,90,135]`，单位为度，按 head 循环分配 |
| `spacing` | 1.0，单位为 Key 像素 |
| `max_step_offset` | 1.0，单位为 Key 像素，设 0 时固定为直线 |
| `chunk_size` | 1024 个 Query |

### 开销和验证

| 实验 | 参数量 | Profiler GFLOPs @ 960×960 |
|---|---:|---:|
| `baseline_sfs` | 3,164,106 | 20.3971 |
| `baseline_snake_sfs` | 3,174,298 | 20.5853 |
| `baseline_lfp_sfs` | 3,164,403 | 20.4443 |
| `baseline_lfp_snake_sfs` | 3,174,595 | 20.6325 |

数据来自 Ultralytics 8.4.101、batch=1 的完整 CPU 前向。Profiler 未包含 `grid_sample` 的双线性算术成本。默认 5 点时，补计每点 7 次插值运算和各点归约约为 0.0899 GFLOPs。batch=16、1024 Query 分块时，单块 FP32 采样值张量为 40 MiB，采样网格为 5 MiB，步长预测张量为 2 MiB。P3 不分块时，仅采样值张量为 562.5 MiB。以上为单张量容量估算。训练时沿用分块重算，GPU 总峰值需要在目标机器实测。

测试覆盖零偏移、中心锚、同方向 head 的独立预测、矩形特征的坐标归一化与边界采样、分块前向、CPU BF16 AMP 反传、整网前向与反向、checkpoint 恢复和权重初始化。两个实验分别迁移 586/769 与 586/775 个张量。训练参数、FPN/PAN 和 Detect 接线与对应的 SFS 实验一致。裂缝检测收益仍待后续训练与评估。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/baseline_snake_sfs.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/baseline_lfp_snake_sfs.yaml
```
