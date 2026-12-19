# YOLO26 Baseline 与 P2 检测头实验

## 1. 模型结构与目标

E0 Baseline 使用原始 YOLO26n 的 P3/P4/P5 三尺度检测，作为 P2 实验的对照。

E2 在 YOLO26n 的 P3/P4/P5 检测基础上增加 P2 高分辨率分支，以改善小 Crack 和小面积 Spalling 的检测。模型使用标准 Ultralytics 层，Detect 接收 P2/P3/P4/P5 四个尺度的特征。训练和评估类别为 Crack、Spalling、Water stain。

在输入为 `960 × 960` 时，四个 Detect 输入的形状分别为 `[B,32,240,240]`、`[B,64,120,120]`、`[B,128,60,60]` 和 `[B,256,30,30]`。

## 2. 训练配置

E0 Baseline 使用 `yolo_detector/configs/experiments/baseline.yaml`，默认输入尺寸为 960，运行目录为 `outputs/yolo/runs/baseline`。

E2 `p2` 是历史实验，沿用 Ultralytics 默认的预训练加载方式。配置如下。

- 实验配置为 `yolo_detector/configs/experiments/p2.yaml`。
- 模型结构为 `yolo_detector/configs/models/yolo26_p2.yaml`。
- 训练使用 `data/derived/yolo/augmented/data.yaml` 和预训练权重 `checkpoints/weights/yolo26n.pt`。
- 默认训练 100 轮，batch size 为 16，输入尺寸为 960，运行目录为 `outputs/yolo/runs/p2`。

`p2_mapped.yaml` 复用相同模型、数据和训练设置，通过 `weight_mapping.layers` 指定主干和颈部层的映射，通过 `weight_mapping.detect` 按步幅指定 Detect 分支的映射。迁移在训练模型构建时完成，新层与不兼容张量保留初始化值。运行报告为 `outputs/yolo/runs/p2_mapped/weight_mapping.json`。后续 P2 模块实验以 `p2_mapped` 或其已验证有效的衍生实验为基准。

两个实验共用三分类增强数据。生成流程从 `data/current/data` 读取原始标注，按 `data/current/splits` 中的固定划分转换，再仅对训练集增强。生成命令见 [YOLO Detector](../../yolo_detector/README.md#prepare-the-dataset)。

从仓库根目录启动训练：

```bash
python yolo_detector/scripts/train.py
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

## 5. P2 mapped + LFP

四尺度实验为 `p2_mapped_lfp`，三尺度消融为 `p2_mapped_lfp_3scale`，两者均使用显式预训练权重映射。历史 run 目录分别为 `p2_lfp` 和 `p2_lfp_3scale`，其中的 checkpoint、日志及评估文件保留原路径。使用新名称指定 checkpoint 时，缺少对应文件会回退到同名文件的历史路径。需复用历史消融结果时，可以显式指定原 checkpoint 路径。新特征统计输出写入 `outputs/yolo/analysis/p2_mapped_lfp/`。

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
| `p2_mapped` | 2,516,504 | 16.9596 |
| `p2_mapped_lfp` | 2,516,900 | 17.0769 |
| 增量 | 396 | 0.1173 |

GFLOPs 使用 PyTorch Profiler 对 batch=1 的完整 960×960 输入前向计数，覆盖卷积、矩阵乘法及 profiler 支持的逐元素算子。Ultralytics 默认 `get_flops` 使用 THOP 和步幅外推，本模型在该口径下为 16.8890 GFLOPs。

Ultralytics 8.4.101 下验证了小波重建、PyWavelets 子带对照、CPU AMP、四层 LFP 梯度、960×960 四尺度前向、检查点重载和训练初始化后的官方权重一致性。本地没有 CUDA 设备，CUDA AMP 测试跳过。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp.yaml
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp_3scale.yaml

python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/p2_mapped_lfp/weights/best.pt \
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

## 7. P2 mapped + Snake-SFS

`p2_mapped_snake_sfs` 以 `p2_mapped` 为对照，替换 FPN 自顶向下的三处 Upsample + Concat。每处由浅层侧向特征提供 Query，由较深层特征提供 Key/Value，输出继续送入原位置的 C3k2。P3→P2 直接查询 Backbone L2。实验沿用对照组的数据、训练和评估设置，包括 960 输入、batch 16、100 epochs、12 workers、seed 0 和 deterministic。训练入口仅提供 P2 mapped 的 Snake-SFS 配置，原 Baseline 派生模型的结构 YAML 可用于复现历史结果。

蛇形路径采用 DSConv 从中心向两侧累积有界位移的规则。每块 Query 独立执行采样，训练期间沿用分块梯度重算。 [DSConv 论文 §3.1](https://openaccess.thecvf.com/content/ICCV2023/html/Qi_Dynamic_Snake_Convolution_Based_on_Topological_Geometric_Constraints_for_Tubular_ICCV_2023_paper.html)

### 坐标与张量

每个 head 有单位切向量 `t=(cos θ, sin θ)` 和法向量 `n=(-sin θ, cos θ)`，默认角度按 `0°, 45°, 90°, 135°` 循环。Query 展平为 `B×Q×C`。零初始化的线性层为每个 Query 和 head 独立预测 `P−1` 条边的法向步长，输出为 `B×Q×heads×(P−1)`。Tanh 将每步限制在 ±`max_step_offset`。从固定中心分别向左、右累积，得到 `B×Q×heads×P` 的法向位移。

将位移加到等距直线上的各点，形成 `B×Q×heads×P×2` 的 Key 像素偏移。x、y 分别除以 Key 宽和高，再加归一化的 Query 像素中心。双线性采样采用越界零填充。中心点始终锚定，切向间距固定，法向相邻步长有界。采样的加权结果恢复为 `B×Q×C`，输出恢复为 `B×C×Hq×Wq`。默认 5 点使中心两侧各有两个点。偶数配置以 `(P−1)//2` 为锚，保留中心实采样点。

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

### 网络连接

Backbone L0–L10 沿用 P2 mapped。以下尺寸为 960×960 输入下的 C×H×W。

| 层 | 路径 | 模块 | 输入层 | 输出 |
|---|---|---|---|---|
| L11 | P5→P4 | Snake-SFS | L10 Key/Value（256×30×30），L6 Query（128×60×60） | 128×60×60 |
| L12 | FPN | C3k2 | L11 | 128×60×60 |
| L13 | P4→P3 | Snake-SFS | L12 Key/Value（128×60×60），L4 Query（128×120×120） | 128×120×120 |
| L14 | FPN | C3k2 | L13 | 64×120×120 |
| L15 | P3→P2 | Snake-SFS | L14 Key/Value（64×120×120），L2 Query（64×240×240） | 64×240×240 |
| L16 | FPN | C3k2 | L15 | 32×240×240 |
| L17 | PAN | Conv | L16 | 32×120×120 |
| L18 | PAN | Concat | L17、L14 | 96×120×120 |
| L19 | PAN | C3k2 | L18 | 64×120×120 |
| L20 | PAN | Conv | L19 | 64×60×60 |
| L21 | PAN | Concat | L20、L12 | 192×60×60 |
| L22 | PAN | C3k2 | L21 | 128×60×60 |
| L23 | PAN | Conv | L22 | 128×30×30 |
| L24 | PAN | Concat | L23、L10 | 384×30×30 |
| L25 | PAN | C3k2 | L24 | 256×30×30 |
| L26 | 检测头 | Detect | L16、L19、L22、L25 | stride 4、8、16、32 |

Detect 的 one-to-many 和 one-to-one 分类分支中间宽度均为 32。

### 官方权重迁移

沿用 `checkpoints/weights/yolo26n.pt` 和 P2 mapped 的匹配规则。官方层 L0–L10 原位迁移，L13→L12、L16→L14、L17→L20、L19→L22、L20→L23、L22→L25，Detect L23→L26。官方 P3–P5 分支索引 0、1、2 映射到新模型的 1、2、3。P2 新增路径与三个 Snake-SFS 保留初始参数。由于原 FPN 的 Concat 被替换，官方 L13、L16 的 `cv1.conv.weight` 输入通道发生变化，形状校验会跳过这两个张量。训练入口将逐张量匹配和跳过原因写入运行目录的 `weight_mapping.json`。

| 实验 | 迁移张量 | 形状不符 | 不兼容的 BN 统计 | 无对应来源 |
|---|---:|---:|---:|---:|
| `p2_mapped` | 588/902 | 102 | 18 | 194 |
| `p2_mapped_snake_sfs` | 586/993 | 104 | 18 | 285 |

### 计算、内存和验证

| 实验 | 参数量 | Profiler GFLOPs | CPU 进程峰值 RSS |
|---|---:|---:|---:|
| `p2_mapped` | 2,516,504 | 16.960 | 1156.9 MiB |
| `p2_mapped_snake_sfs` | 3,271,280 | 30.498 | 1291.0 MiB |

以上使用 Ultralytics 8.4.101、官方映射权重和 960×960 单图 FP32。GFLOPs 来自 CPU 前向的 PyTorch Profiler，尚需补计 `grid_sample` 的双线性插值和采样点归约，估计约 0.234 GFLOPs。三处 Snake-SFS 的 Profiler 计数分别约为 1.604、6.179、6.464 GFLOPs。RSS 为独立进程的前向和反向峰值。

P3→P2 有 57,600 个 Query。按 batch 16、FP32、每块 1024 个 Query 估算，该融合每块采样值为 20 MiB，采样网格为 5 MiB。去掉分块后，P2 单个完整采样值张量约为 1125 MiB。完整 P2 采样点权重张量约为 140.6 MiB。以上是单张量开销，CUDA 总峰值取决于激活、梯度、优化器、精度和运行时分配。

960×960 CPU 单图前向与反向完成，两组 Detect 分支均产生 76,500 个位置，三处 Snake-SFS 的偏移预测均获得有限且非零梯度。Snake-SFS、权重映射和 LFP 回归测试合计 35 项通过、2 项 CUDA 测试跳过。测试覆盖 YAML、连接、矩形坐标和插值、四尺度 Detect、CPU BF16、checkpoint 重载和官方权重初始化。当前环境没有 CUDA，960×960、batch 16 下的 GPU AMP 数值稳定性、峰值显存和 OOM 风险仍待实测。

在项目根目录执行，训练输出默认位于 `outputs/yolo/runs/p2_mapped_snake_sfs`。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_snake_sfs.yaml
python yolo_detector/scripts/evaluate.py \
  --model outputs/yolo/runs/p2_mapped_snake_sfs/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml
```

### P3→P2 单路径消融

根据已有三处替换实验的表现，部分置信度下裂缝召回率有所改善，但整体召回率、小裂缝召回率和水渍召回率下降。`p2_mapped_snake_sfs_p2_only` 用于检验仅替换最高分辨率的 P3→P2 融合能否改善细小裂缝检测，同时保留 P3、P4 的原始 FPN 融合。检测收益有待训练后验证。

| 路径 | 模块与层号 | 960 输入下的输出 C×H×W |
|---|---|---|
| P5→P4 | L11 Upsample → L12 Concat（L6 侧向）→ L13 C3k2 | 128×60×60 |
| P4→P3 | L14 Upsample → L15 Concat（L4 侧向）→ L16 C3k2 | 64×120×120 |
| P3→P2 | L17 Snake-SFS（L16 Key/Value、L2 Query）→ L18 C3k2 | L17 为 64×240×240，L18 为 32×240×240 |
| PAN | L19–L27，拼接侧支依次为 L16、L13、L10 | P3、P4、P5 分别为 64×120×120、128×60×60、256×30×30 |
| Detect | L28 接收 L18、L21、L24、L27 | stride 4、8、16、32，分类隐藏通道 32 |

Backbone L0–L10、两条上层 FPN 路径和 PAN 的结构沿用 `p2_mapped`。L17 复用三处替换版 P3→P2 的全部配置，包括 8 个 Head、每 Head 5 点、0°/45°/90°/135°、采样间距和最大单步偏移 1.0、每块 1024 Query 及训练期分块重算。数据、训练和评估设置与对照一致。

官方层 L0–L16 原位映射，L17→L22、L19→L24、L20→L25、L22→L27，Detect L23→L28。P3–P5 分支索引仍为 `{0: 1, 1: 2, 2: 3}`。原先在三处替换版跳过的官方 L13 和 L16 首层卷积均可加载。L17 Snake-SFS 和 P2 专用路径仍使用模型初始化。

三组均用 Ultralytics 8.4.101、同一份官方初始权重和 960×960 单图 FP32 重新测量。

| 实验 | 迁移张量 | 参数量 | Profiler GFLOPs | CPU 前向与反向进程峰值 RSS |
|---|---:|---:|---:|---:|
| `p2_mapped` | 588/902 | 2,516,504 | 16.960 | 1,222.4 MiB |
| `p2_mapped_snake_sfs_p2_only` | 588/932 | 2,601,952 | 23.187 | 1,460.8 MiB |
| `p2_mapped_snake_sfs` | 586/993 | 3,271,280 | 30.498 | 1,529.0 MiB |

Profiler 未计入 `grid_sample` 的双线性插值和采样点归约，单路径版约另有 0.144 GFLOPs，三处替换版约另有 0.234 GFLOPs。单路径版比对照多 85,448 个参数和 6.228 Profiler GFLOPs，比三处替换版少 669,328 个参数和 7.311 Profiler GFLOPs。

按 batch 16 和 1024 Query 分块估算，单路径版的 FP32 采样值每块为 20 MiB，三处替换版的 P3、P4 每块均为 40 MiB。两版 P2 完整采样点权重张量均约为 140.6 MiB，并保留分块梯度重算。这些是单张量开销。当前环境无 CUDA，GPU 训练峰值显存、AMP 和 batch 16 的 OOM 风险仍待实测。

相关单元测试 27 项通过，1 项 CUDA 测试跳过。960×960 CPU 单图前向和反向均通过，两套 Detect 分支各有 76,500 个位置。单路径版的偏移预测权重梯度有限且非零，范数为 0.0412。已验证上层 FPN、PAN、四尺度 Detect 和官方映射权重，未启动正式训练或数据集评估。

在项目根目录执行，运行目录为 `outputs/yolo/runs/p2_mapped_snake_sfs_p2_only`。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_snake_sfs_p2_only.yaml
```

三个 checkpoint 齐备后，使用同一验证集、分辨率和置信度评估参数。比较 `metrics.csv` 的整体、Crack 和 Water stain Recall，以及 `size_buckets.csv` 中 Crack 的 small 分桶。

```bash
python yolo_detector/scripts/eval_conf_sweep.py \
  --name snake_sfs_p2_ablation_960 \
  --model p2_mapped p2_mapped/weights/best.pt \
  --model p2_mapped_snake_sfs p2_mapped_snake_sfs/weights/best.pt \
  --model p2_mapped_snake_sfs_p2_only p2_mapped_snake_sfs_p2_only/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --batch 16 --device cuda:0 \
  --fppi 0.1 --fppi 0.5 --fppi 1 --fp-budget 20
```

## 8. P3→P2 残差 Snake-SFS 消融

`p2_mapped_snake_sfs_p2_only_residual` 以 `p2_mapped` 为对照。在 L18 原始拼接特征上叠加蛇形采样分支，检验保留原始融合能否改善小裂缝召回，同时减少对其他类别的干扰。四组比较命令见 [YOLO README](../../yolo_detector/README.md#recall-oriented-confidence-sweep)。

### 计算与监控

L19 的输入顺序为 L16、L2、L18。Snake-SFS 使用 L16 作为 Key/Value，L2 作为 Query。它沿用 8 个 Head、每 Head 5 点、0°/45°/90°/135° 四个方向、间距 1.0、最大单步法向偏移 1.0、每块 1024 个 Query、混合精度和训练期分块重算。

```python
base = concat(upsample(p3), p2)
snake = snake_sfs([p3, p2])
residual = proj(snake)
fused = base + alpha * residual
p2_out = c3k2(fused)
```

两路名义通道按模型宽度分别缩放。投影使用无偏置的 1×1 Conv2d，输出宽度为两路实际通道数之和，使用 PyTorch 默认非零初始化。n 尺度下 Snake-SFS 输出 64×240×240，投影后为 128×240×240。独立标量 `alpha` 初始化为 0，允许取负值。每次前向均计算残差分支。首次反传时分支内部参数梯度为零，`alpha` 可从投影特征获得梯度。

运行目录为 `outputs/yolo/runs/p2_mapped_snake_sfs_p2_only_residual`。训练初始化导出 `weight_mapping.json`，每个训练 epoch 结束后将从 1 开始的 epoch 和训练模型的 `alpha.detach().item()` 追加到 `residual_stats.csv`。这个数值反映残差系数，实际贡献还取决于投影特征的幅值。

### 完整连接与尺寸

以下为 YOLO26n、输入 3×960×960 时的实测尺寸，省略 batch 维度。

| 层 | 模块 | 输入层 | 输出 C×H×W |
|---|---|---|---|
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
| L11 | Upsample ×2 | L10 | 256×60×60 |
| L12 | Concat | L11、L6 | 384×60×60 |
| L13 | C3k2 | L12 | 128×60×60 |
| L14 | Upsample ×2 | L13 | 128×120×120 |
| L15 | Concat | L14、L4 | 256×120×120 |
| L16 | C3k2 | L15 | 64×120×120 |
| L17 | Upsample ×2 | L16 | 64×240×240 |
| L18 | Concat | L17、L2 | 128×240×240 |
| L19 | ResidualSnakeSFS | L16、L2、L18 | 128×240×240 |
| L20 | C3k2 | L19 | 32×240×240 |
| L21 | Conv | L20 | 32×120×120 |
| L22 | Concat | L21、L16 | 96×120×120 |
| L23 | C3k2 | L22 | 64×120×120 |
| L24 | Conv | L23 | 64×60×60 |
| L25 | Concat | L24、L13 | 192×60×60 |
| L26 | C3k2 | L25 | 128×60×60 |
| L27 | Conv | L26 | 128×30×30 |
| L28 | Concat | L27、L10 | 384×30×30 |
| L29 | C3k2 | L28 | 256×30×30 |
| L30 | Detect | L20、L23、L26、L29 | stride 4、8、16、32 |

两套 Detect 分支均有 76,500 个位置，原始框和分类分数分别为 B×4×76,500 和 B×3×76,500。

### 权重、开销与验证

实验沿用 `p2_mapped` 训练设置，包括增强数据集、960 输入、100 epochs、batch 16、12 workers、seed 0、deterministic 和关闭加权采样。官方 `checkpoints/weights/yolo26n.pt` 按 SHA-256 校验。L0–L16 原位迁移，另有 L17→L24、L19→L26、L20→L27、L22→L29、Detect L23→L30。两套 Detect 的 P3–P5 分支均按 `{0: 1, 1: 2, 2: 3}` 迁移。共迁移 300 个参数张量和 288 个缓冲区。其余 346 个张量中，102 个形状不匹配，18 个是通道不匹配的 BN 计数器，226 个没有对应来源。L19 的 32 个状态项和 P2 专用路径保留自身初始化。

| 实验 | 迁移张量 | 参数量 | Profiler GFLOPs | CPU 进程峰值 RSS |
|---|---:|---:|---:|---:|
| `p2_mapped` | 588/902 | 2,516,504 | 16.960 | 1,425.0 MiB |
| `p2_mapped_snake_sfs` | 586/993 | 3,271,280 | 30.498 | 1,767.1 MiB |
| `p2_mapped_snake_sfs_p2_only` | 588/932 | 2,601,952 | 23.187 | 1,656.2 MiB |
| `p2_mapped_snake_sfs_p2_only_residual` | 588/934 | 2,612,193 | 24.374 | 1,554.0 MiB |

本表在 Ultralytics 8.4.101、PyTorch 2.9.1 下重新测量。GFLOPs 为 960 单图 FP32 前向的 PyTorch Profiler 计数，未覆盖全部算子。双线性插值与采样点归约在单路径两版约另需 0.144 GFLOPs，在三处替换版约另需 0.234 GFLOPs。残差版较 P2 mapped 增加 95,689 个参数和约 7.415 Profiler GFLOPs。

RSS 为独立 CPU 进程首次 960 单图前向和反传的峰值，受内存分配器影响。batch 16 下单个 128×240×240 投影结果约占 450 MiB（FP32）或 225 MiB（FP16）。CUDA 峰值显存和 batch 16 的训练稳定性待实测。

YOLO 单元测试通过 72 项，3 项 CUDA 测试因无可用设备跳过。对齐所有共享状态后，零系数模型在 960 输入下与 P2 mapped 的最终预测和两套原始输出逐值一致。独立 CPU 反传使用官方映射权重和合成输入，首次 alpha 梯度约为 −0.01411，投影权重梯度为零。将 alpha 设为 −0.125 后，偏移预测和投影权重梯度范数分别约为 0.00318、0.01362。已验证 CPU BF16、checkpoint 重载、评估入口、训练初始化和逐 epoch 记录。实际检测指标需训练后评估。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_snake_sfs_p2_only_residual.yaml
```

## 9. 四尺度 LFP 与 P2 残差蛇形采样

`p2_mapped_lfp_snake_sfs_p2_only_residual` 补齐双因素消融的第四组。比较有无 LFP 时加入 P2 残差分支的效果，检验高频净化能否降低背景误检并保留细小裂缝召回。相同置信度下查看背景误检数、Crack 的 small 分桶召回及 GT Coverage，再按全部 FP 预算比较召回。检测收益待实测。

L23 使用 L20 作为 Key/Value，L11 作为 Query，L22 作为主路径，计算 `L22 + alpha * proj(SnakeSFS([L20, L11]))`。蛇形分支输出 64×240×240，经 1×1 无偏置卷积投影到 128×240×240。alpha 从零开始。沿用四尺度 LFP 的独立参数和原残差分支的 8 个头、5 点、四方向、间距和最大偏移 1.0、1024 Query 分块与梯度重算。

### 960×960 单图网络连接

| 层 | 模块 | 输入 | 输出 C×H×W |
|---|---|---|---|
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
| L15 | nn.Upsample | L14 | 256×60×60 |
| L16 | Concat | L15、L13 | 384×60×60 |
| L17 | C3k2 | L16 | 128×60×60 |
| L18 | nn.Upsample | L17 | 128×120×120 |
| L19 | Concat | L18、L12 | 256×120×120 |
| L20 | C3k2 | L19 | 64×120×120 |
| L21 | nn.Upsample | L20 | 64×240×240 |
| L22 | Concat | L21、L11 | 128×240×240 |
| L23 | ResidualSnakeSFS | L20、L11、L22 | 128×240×240 |
| L24 | C3k2 | L23 | 32×240×240 |
| L25 | Conv | L24 | 32×120×120 |
| L26 | Concat | L25、L20 | 96×120×120 |
| L27 | C3k2 | L26 | 64×120×120 |
| L28 | Conv | L27 | 64×60×60 |
| L29 | Concat | L28、L17 | 192×60×60 |
| L30 | C3k2 | L29 | 128×60×60 |
| L31 | Conv | L30 | 128×30×30 |
| L32 | Concat | L31、L14 | 384×30×30 |
| L33 | C3k2 | L32 | 256×30×30 |
| L34 | Detect | L24、L27、L30、L33 | stride 4、8、16、32 |

L34 两套分支的框和分类原始形状分别为 1×4×76,500、1×3×76,500。共享参数对齐且 alpha 为零时，预测和两套原始输出与四尺度 LFP 对照逐值相等。

### 迁移与资源开销

校验官方 `checkpoints/weights/yolo26n.pt` 的 SHA-256 后，L0–L10 原位加载，L11–L16→L15–L20，L17→L28、L19→L30、L20→L31、L22→L33，Detect L23→L34，两套分支均按 0→1、1→2、2→3 映射。四组实际迁移的 588 个来源一致。组合组包含 300 个参数张量和 288 个缓冲区，354 个保留初始化，其中形状不符 102 个、BN 通道不兼容 18 个、无映射 234 个。

| 实验 | 参数量 | 相对 P2 mapped 增量 | GFLOPs | 相对增量 | CPU 峰值 RSS |
|---|---:|---:|---:|---:|---:|
| P2 mapped | 2,516,504 | 0 | 16.960 | 0 | 1414.8 MiB |
| 四尺度 LFP | 2,516,900 | 396（0.016%） | 17.077 | 0.117（0.69%） | 1511.5 MiB |
| P2 残差 | 2,612,193 | 95,689（3.80%） | 24.374 | 7.415（43.72%） | 1798.2 MiB |
| 两者组合 | 2,612,589 | 96,085（3.82%） | 24.492 | 7.532（44.41%） | 1536.3 MiB |

使用 Ultralytics 8.4.101、PyTorch 2.9.1、960 单图 FP32。PyTorch Profiler 前向计数未完整覆盖 grid_sample 双线性插值、归约、归一化、Softmax、偏移累积、Haar 子带重排和门控选择。RSS 为独立进程首次前向与反传峰值，受分配器影响。batch 16 时单个 P2 投影张量占 FP16 225 MiB 或 FP32 450 MiB，LFP 还会保留 FP32 小波中间量。存在 OOM 风险，CUDA 峰值与 AMP 稳定性待实测。

YOLO 单元测试 74 项通过、3 项 CUDA 跳过。四个 LFP 梯度有效，960 单图官方映射模型首次 alpha 梯度约 −0.01605，alpha 设为 −0.125 后偏移和投影梯度范数约 0.00532 和 0.03351。合成样本通过 checkpoint 重载和置信度扫描。训练时在 `outputs/yolo/runs/p2_mapped_lfp_snake_sfs_p2_only_residual/` 记录 `weight_mapping.json`、`metadata.json`、逐轮 `residual_stats.csv`、`results.csv` 及 `weights/{best,last}.pt`。

### 训练与四组统一评估

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp_snake_sfs_p2_only_residual.yaml
```

```bash
python yolo_detector/scripts/eval_conf_sweep.py \
  --name lfp_residual_factorial_960 \
  --model p2_mapped p2_mapped/weights/best.pt \
  --model p2_mapped_lfp p2_mapped_lfp/weights/best.pt \
  --model p2_mapped_snake_sfs_p2_only_residual p2_mapped_snake_sfs_p2_only_residual/weights/best.pt \
  --model p2_mapped_lfp_snake_sfs_p2_only_residual p2_mapped_lfp_snake_sfs_p2_only_residual/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --batch 16 --device cuda:0 \
  --fppi 0.1 --fppi 0.5 --fppi 1 --fp-budget 20
```

## 10. P2 残差动态混合采样

`p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual` 只改变第 9 节模型的 L23。实验检验局部特征能否帮助模型在连续轨迹与环绕采样间分配权重。应首先与四尺度 LFP + 残差 Snake 比较，再结合 P2 mapped 和 P2 mapped + LFP 评估收益。路由偏好和检测效果需要训练后分别验证。

### 特征与坐标

沿用第 9 节的完整层表。L20 提供 64×120×120 Key/Value，L11 提供净化后的 64×240×240 Query，L22 提供原始 128×240×240 Concat。L23 输出仍为 128×240×240。L24、L27、L30、L33 输入 L34 Detect，步幅为 4、8、16、32。

1. 共享 Query、Key、Value 投影。8 个头每头 8 通道，分别对自己的 5 个点做 Softmax。头 0–3 沿 0°、45°、90°、135° 以 1 像素间隔采样。中心固定，Query 预测两侧法向步长，Tanh 限幅为 1，向两端累加。
2. 头 4–7 复用历史提交 `44bc291` 的单层 `generate_structured_grid`。组内头号 h=0…3，点号 p=0…4。角度 θ=2π(h/4+p/5)，半径 r=1+p，偏移为 r(cos θ, sin θ) 加上每头每点的可学习二维残差。该残差零初始化，跨图像与 Query 共享。为兼容 MuSGD 的矩阵更新，参数存为 4×10，采样时还原为 4×5×2。
3. 两组按 Key 宽、高归一化偏移，加到归一化 Query 像素中心。每 1024 个 Query 合用一次双线性 `grid_sample`，保持零填充、`align_corners=False`、FP32 坐标及分块反向重算。
4. L11 直接经过零初始化的 1×1 卷积和通道 Softmax，输出 B×2×240×240。按 Query 的行优先顺序展开。聚合后的两组特征各为 B×57600×32。拼接 `[2 w_snake F_snake, 2 w_spiral F_spiral]` 后执行共享输出投影、`LayerNorm(query + query * attention)`，恢复空间维度。初始门值均为 0.5，两组始终计算。
5. L23 返回 `L22 + alpha * proj(mixed)`。无偏置 1×1 投影将 64 通道变为 128 通道。可正可负的 alpha 初值为零。第一次反传仅 alpha 在该残差分支获得非零梯度，随后检测损失可更新两组偏移、Router 及投影。没有辅助损失或人工类别规则。

### 初始化和训练记录

实验继承原残差配置的增强集、训练参数及映射。使用官方 `checkpoints/weights/yolo26n.pt`，SHA256 为 `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`。原 L0–10 → L0–10，L11–16 → L15–20，L17/19/20/22 → L28/30/31/33，Detect L23 → L34，分支 0/1/2 → 1/2/3。四组的 588 个源张量名一致，两个残差模型的源与目标逐项一致。新模型迁移 588/946，其中 300 个参数张量、288 个缓冲区。跳过 102 个形状不匹配、18 个 BN 通道不兼容及 238 个未映射张量。四个 LFP 和整个 L23 保留自身初始化。

训练输出在 `outputs/yolo/runs/p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual/`。保留 `weight_mapping.json` 与 `residual_stats.csv`。新增 `router_stats.csv`，每个 epoch 按训练批次的全部 P2 位置等权合并均值、总体标准差和平均熵 −Σ w log w（nats）。仅在采样重算区外的 Router 前向收集，脱离计算图，排除验证，重试 epoch 时重置。可运行 `python audit_snake_lfp.py` 检查映射与路由统计。

### 960 单图开销与验证

| 模型 | 参数量 | 前向 GFLOPs | CPU 峰值 RSS |
|---|---:|---:|---:|
| P2 mapped | 2,516,504 | 16.960 | 1424.8 MiB |
| 加四尺度 LFP | 2,516,900 | 17.077 | 1502.1 MiB |
| LFP + P2 残差 Snake | 2,612,589 | 24.492 | 1870.3 MiB |
| LFP + P2 残差动态混合 | 2,611,719 | 24.390 | 1522.2 MiB |

Ultralytics 8.4.101、PyTorch 2.9.1、FP32、独立 CPU 进程、seed 0。减少四头动态偏移预测的 1,040 个参数，增加 40 个螺旋偏移参数和 130 个 Router 参数，净减少 870 个（0.033%）。Profiler 估算减少 0.1015 GFLOPs（0.41%），未完整覆盖插值、Softmax、归一化和归约。RSS 为首次合成输入前向与反向的进程峰值，本次差 −348.1 MiB，分配器波动较大。batch 16 时 FP32 门值张量约 7.03 MiB，每块采样值约 20 MiB。未验证 CUDA、GPU AMP、显存峰值和 batch 16 的 OOM 风险。

YOLO 单测 81 项通过，4 项因无 CUDA 跳过。960 全网前向及反传、共享权重下两路 Detect 与 LFP 对照逐值一致、分块梯度、CPU BF16、重载和路由统计均通过。官方映射后的合成输入首次 alpha 梯度约 −0.00353。用临时 checkpoint 和合成样本跑通四组置信度扫描，另以两张真实验证图检查多边形统计和可视化。以上仅验证实现。

### AutoDL 使用

从仓库根目录执行，训练完成且四份权重就绪后再扫描。若 Ultralytics 为重复运行分配了新目录，请按实际目录选择权重。

```bash
python yolo_detector/scripts/train.py --config yolo_detector/configs/experiments/p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual.yaml

python yolo_detector/scripts/eval_conf_sweep.py \
  --name dynamic_mixed_sfs_960 \
  --model p2_mapped p2_mapped/weights/best.pt \
  --model p2_mapped_lfp p2_mapped_lfp/weights/best.pt \
  --model lfp_snake p2_mapped_lfp_snake_sfs_p2_only_residual/weights/best.pt \
  --model lfp_dynamic p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --batch 16 --device cuda:0 \
  --fppi 0.1 --fppi 0.5 --fppi 1 --fp-budget 20

python yolo_detector/scripts/analyze_mixed_router.py \
  --model outputs/yolo/runs/p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual/weights/best.pt \
  --data data/derived/yolo/augmented/data.yaml --split val --imgsz 960 --device cuda:0
```

分析脚本仅推理。默认增强数据集自动查找 `data/current/data` 下的同名 LabelMe 多边形。可指定 `--mask-dir` 提供原尺寸同名索引 PNG（0 背景，1 裂缝，2 剥落，3 水渍，255 忽略）或 LabelMe JSON。优先使用显式 PNG，其次为多边形，也支持 YOLO 分割标签。仅有 YOLO 框时记录 `gt_box_approximation`，框内背景会影响解释。

将 P2 权重按像素中心双线性映回原图，排除 LetterBox 填充。同类取并集，跨类重叠忽略，剩余未标注像素算背景。按原图像素加权，空区域不填数值。结果保存到 `outputs/yolo/analysis/p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual/<UTC时间>/` 的 `router_regions.csv`、`router_per_image.csv`、`settings.json`。默认对完整 split 统计，仅为前 20 张图保存 Snake 和 Spiral 热力图及叠加图，色标固定为 0–1。可用 `--visual-limit` 控制数量。
