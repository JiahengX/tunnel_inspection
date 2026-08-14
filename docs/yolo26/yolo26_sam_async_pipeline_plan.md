# YOLO26 + SAM 异步流水线整合计划

## 1. 项目目标

将 YOLO26 与 SAM 整合为一个自动隧道病害分割系统：

- YOLO26 作为前端轻量检测器，负责快速定位病害并输出 bounding box。
- SAM 作为后端精细分割器，根据 YOLO26 输出的 bounding box 生成病害 mask。
- YOLO 与 SAM 之间通过线程安全队列传递任务。
- 对多张图像采用流水线异步调度：
  - YOLO 检测下一张图像时；
  - SAM 同时分割上一张已经完成检测的图像。
- 第一版优先保证结果正确、模块解耦和可测试，不做共享 Encoder，不修改 YOLO26 或 SAM 的内部结构。

---

## 2. 整体数据流

```text
Image Loader
    |
    v
YOLO Worker
    |
    | DetectionTask
    | image_id
    | image_path / image_array
    | boxes
    | classes
    | confidences
    v
Detection Queue
    |
    v
SAM Worker
    |
    | 对同一张图只运行一次 SAM Image Encoder
    | 对该图所有 box 批量或逐个执行 Prompt Encoder + Mask Decoder
    v
Result Queue
    |
    v
Result Writer / Evaluator
    |
    | 保存 mask、可视化图、JSON/CSV 结果
    v
Outputs
```

注意：

- YOLO 和 SAM 都接收原始图像。
- YOLO 的特征不能直接送入 SAM。
- YOLO 只负责生成 box prompt。
- SAM 使用自己的 Image Encoder 对原始图像编码。
- 同一张图片有多个 box 时，SAM Image Encoder 只能运行一次。

---

## 3. 第一阶段实现范围

第一阶段只实现离线图片推理，不考虑视频、Agent、RAG 和动态路由。

目标流程：

```text
输入图片
  -> YOLO26 检测
  -> 过滤低置信度框
  -> 对框进行边界扩张和坐标校验
  -> 将原图送入 SAM Image Encoder
  -> 将 YOLO 框送入 SAM Prompt Encoder
  -> SAM Mask Decoder 输出 mask
  -> 保存结果
```

需要支持：

1. 单张图片推理。
2. 文件夹批量推理。
3. 同一张图片包含多个病害实例。
4. YOLO 未检测到目标时正常跳过，不让程序报错。
5. 每个实例保存类别、置信度、box、mask 和 SAM predicted IoU。
6. 记录各阶段耗时。

---

## 4. 建议项目结构

```text
tunnel_inspection/
│
├── yolo_detector/                 # 独立YOLO项目
│   │
│   ├── configs/
│   │   └── yolo.yaml
│   │
│   ├── weights/
│   │   └── yolo26n.pt
│   │
│   ├── datasets/
│   │   ├── images/
│   │   ├── labels/
│   │   └── data.yaml
│   │
│   ├── yolo/
│   │   ├── detector.py
│   │   ├── trainer.py
│   │   └── evaluator.py
│   │
│   ├── scripts/
│   │   ├── train.py
│   │   ├── predict.py
│   │   └── evaluate.py
│   │
│   ├── outputs/
│   │   ├── runs/
│   │   └── results/
│   │
│   └── README.md
│
│
├── pipeline/              # YOLO + SAM系统
│   │
│   ├── configs/
│   │   └── pipeline.yaml
│   │
│   ├── models/
│   │   ├── yolo_wrapper.py         # 调用训练好的YOLO
│   │   └── sam_segmenter.py        # SAM封装
│   │
│   ├── pipeline/
│   │   ├── schemas.py
│   │   ├── sync_pipeline.py
│   │   ├── async_pipeline.py
│   │   └── workers.py
│   │
│   ├── utils/
│   │   ├── box_utils.py
│   │   ├── image_utils.py
│   │   ├── visualization.py
│   │   └── timing.py
│   │
│   ├── scripts/
│   │   ├── run_single.py
│   │   ├── run_folder.py
│   │   └── benchmark.py
│   │
│   ├── outputs/
│   │
│   └── README.md
│
│
├── sam_defect/                     # 你现在已有SAM微调代码
│
├── sam1_origin/                    # 原始SAM源码
│
├── rag/                            # 后续RAG模块
│
├── docs/
│
├── checkpoints/
│
├── data/
│
├── scripts/
│
├── requirements.txt
│
└── README.md
```

如果现有项目已经有固定目录，不必强制重构，但需要保持以下模块解耦：

- YOLO 检测模块；
- SAM 分割模块；
- 同步推理模块；
- 异步流水线模块；
- 结果保存与评估模块。

---

## 5. 数据结构设计

在 `pipelines/vision/pipeline/schemas.py` 中定义明确的数据结构，避免直接传递结构不清晰的字典。

```python
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Detection:
    box_xyxy: np.ndarray
    class_id: int
    class_name: str
    confidence: float


@dataclass
class DetectionTask:
    image_id: str
    image_path: Path
    image_rgb: np.ndarray
    detections: list[Detection]


@dataclass
class Segmentation:
    box_xyxy: np.ndarray
    class_id: int
    class_name: str
    detection_confidence: float
    mask: np.ndarray
    sam_predicted_iou: float | None


@dataclass
class SegmentationResult:
    image_id: str
    image_path: Path
    image_shape: tuple[int, int]
    segments: list[Segmentation]
    timing: dict[str, float]
    error: str | None = None
```

要求：

- box 坐标统一使用 `xyxy`。
- 坐标以原始图像尺寸为准。
- mask 输出尺寸必须与原始图像一致。
- 队列中不要只传图片路径，建议同时传已经读取的 RGB 图像，减少重复磁盘 I/O。
- 所有队列必须设置最大长度，避免 YOLO 处理速度快于 SAM 时，大量 RGB 图像在内存中堆积。
- 队列最大长度从配置文件读取，第一版可设置为 4，例如 `Queue(maxsize=4)`。
- 如果内存占用过高，再改为只传路径、共享内存引用，或进一步减小队列长度。

---

## 6. YOLO26 检测模块

文件：`models/yolo_detector.py`

建议接口：

```python
class YOLODetector:
    def __init__(
        self,
        weights_path: str,
        device: str = "cuda:0",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        image_size: int = 1024,
    ):
        ...

    def predict(self, image_rgb: np.ndarray) -> list[Detection]:
        ...
```

职责：

1. 加载 YOLO26 Detect 权重。
2. 接收 RGB 图像。
3. 输出原始图像坐标系下的检测框。
4. 根据置信度过滤检测结果。
5. 返回类别、置信度和 box。
6. 不负责 SAM 推理。
7. 不负责保存结果。

需要特别处理：

- 空检测结果；
- 超出图像边界的 box；
- 宽度或高度小于最小阈值的异常 box；
- 重复框；
- 类别名称映射。

---

## 7. YOLO box 后处理

文件：`utils/box_utils.py`

至少实现：

```python
def clip_box(box_xyxy, image_width, image_height):
    ...

def expand_box(box_xyxy, image_width, image_height, padding_ratio=0.05):
    ...

def is_valid_box(box_xyxy, min_size=2):
    ...
```

推荐处理顺序：

```text
YOLO原始框
  -> 转为原图坐标
  -> clip到图像边界
  -> 适度扩张
  -> 再次clip
  -> 检查有效性
  -> 送入SAM
```

扩张 box 的原因：

- YOLO 框可能贴得过紧；
- SAM 需要看到病害周围一定上下文；
- 裂缝和渗水边缘可能超出检测框。

默认先使用：

```yaml
box_padding_ratio: 0.05
```

后续实验比较：

```text
0
0.05
0.10
```

对于特别细小的病害，可以增加最小像素 padding，例如：

```text
padding = max(box_size * ratio, 4 pixels)
```

---

## 8. SAM 分割模块

文件：`models/sam_segmenter.py`

建议接口：

```python
class SAMSegmenter:
    def __init__(
        self,
        model_type: str,
        checkpoint_path: str,
        device: str = "cuda:0",
        multimask_output: bool = False,
    ):
        ...

    def segment(
        self,
        image_rgb: np.ndarray,
        detections: list[Detection],
    ) -> list[Segmentation]:
        ...
```

核心要求：

1. 对一张图像只调用一次 SAM Image Encoder。
2. 在完成 `set_image` 或等价操作后，依次处理该图所有 box。
3. 尽量支持批量 box prompt。
4. 如果当前 SAM API 不方便批量处理，第一版可以逐框运行 decoder，但不能逐框重复运行 image encoder。
5. 将输出 mask 恢复到原图尺寸。
6. 保存 SAM predicted IoU。
7. 支持单 mask 和多 mask 两种模式。

单 mask 模式：

```text
multimask_output = False
```

多 mask 模式：

```text
multimask_output = True
选择 predicted IoU 最高的 mask
```

第一版建议默认使用单 mask，与当前已有 SAM box baseline 保持一致。

---

## 9. 先实现同步版本

文件：`pipelines/vision/pipeline/sync_pipeline.py`

在异步化之前，必须先完成同步版本：

```python
class SyncYoloSamPipeline:
    def __init__(self, detector, segmenter, result_writer):
        ...

    def process_image(self, image_path):
        ...
```

同步流程：

```text
读取图片
  -> YOLO预测
  -> box后处理
  -> SAM分割
  -> 保存结果
```

必须先验证：

- 坐标转换正确；
- mask 与原图对齐；
- 类别和实例没有错位；
- 多个 box 能正确生成多个 mask；
- 空检测不会崩溃；
- 输出结果可视化正确。

异步版本必须与同步版本产生相同结果。

---

## 10. 异步流水线设计

文件：

```text
pipelines/vision/pipeline/workers.py
pipelines/vision/pipeline/async_pipeline.py
```

建议使用：

```python
queue.Queue
threading.Thread
```

第一版不要直接使用 `multiprocessing`，原因：

- CUDA 模型在多进程下初始化和显存管理更复杂；
- 不正确的 fork 方式可能导致 CUDA 错误；
- YOLO 和 SAM 如果使用同一张 GPU，多进程不一定更快；
- 线程加队列更适合先验证流水线结构和 I/O 重叠。

核心队列：

```python
input_queue
detection_queue
result_queue
```

基本结构：

```text
Producer / Image Loader
        |
        v
   input_queue
        |
        v
   YOLO Worker
        |
        v
 detection_queue
        |
        v
    SAM Worker
        |
        v
   result_queue
        |
        v
 Result Writer
```

---

## 11. Worker 职责

### 11.1 Image Loader

职责：

- 遍历输入文件夹；
- 读取图片；
- 转换为 RGB；
- 创建输入任务；
- 放入 `input_queue`；
- 所有任务结束后放入 sentinel。

Sentinel 可以使用：

```python
None
```

---

### 11.2 YOLO Worker

伪代码：

```python
def yolo_worker(input_queue, detection_queue, detector):
    while True:
        task = input_queue.get()

        if task is None:
            detection_queue.put(None)
            input_queue.task_done()
            break

        try:
            detections = detector.predict(task.image_rgb)
            detections = postprocess_boxes(
                detections,
                image_shape=task.image_rgb.shape,
            )

            detection_task = DetectionTask(
                image_id=task.image_id,
                image_path=task.image_path,
                image_rgb=task.image_rgb,
                detections=detections,
            )
            detection_queue.put(detection_task)

        except Exception as exc:
            detection_queue.put(make_error_task(task, exc))

        finally:
            input_queue.task_done()
```

---

### 11.3 SAM Worker

伪代码：

```python
def sam_worker(detection_queue, result_queue, segmenter):
    while True:
        task = detection_queue.get()

        if task is None:
            result_queue.put(None)
            detection_queue.task_done()
            break

        try:
            if not task.detections:
                result = make_empty_result(task)
            else:
                segments = segmenter.segment(
                    image_rgb=task.image_rgb,
                    detections=task.detections,
                )
                result = make_segmentation_result(task, segments)

            result_queue.put(result)

        except Exception as exc:
            result_queue.put(make_error_result(task, exc))

        finally:
            detection_queue.task_done()
```

---

### 11.4 Result Writer

职责：

- 保存每张图的最终可视化；
- 保存每个实例的二值 mask；
- 保存结构化 JSON；
- 可选保存 CSV 汇总；
- 记录错误；
- 不阻塞 GPU worker 太久。

推荐输出：

```text
outputs/
├── visualizations/
│   └── image_001.jpg
├── masks/
│   └── image_001/
│       ├── instance_000_crack.png
│       └── instance_001_spalling.png
├── json/
│   └── image_001.json
├── results.csv
└── timing.csv
```

---

## 12. 单 GPU 与双 GPU 策略

### 单 GPU

如果 YOLO 和 SAM 都放在 `cuda:0`：

- 队列可以实现解耦和 I/O 重叠；
- 但两个 CUDA 推理任务不一定真正并行；
- 不要默认异步一定更快；
- 需要通过 benchmark 验证。

第一版建议：

```yaml
yolo_device: cuda:0
sam_device: cuda:0
```

重点优化：

- SAM 图像编码只执行一次；
- 多 box 批处理；
- FP16/BF16；
- 避免重复图像预处理；
- 合理 batch；
- 减少 CPU 和 GPU 之间的数据复制。

### 双 GPU

如果未来有两张 GPU：

```yaml
yolo_device: cuda:0
sam_device: cuda:1
```

此时流水线更可能实现真正重叠：

```text
GPU0: YOLO(image N+1)
GPU1: SAM(image N)
```

代码接口必须提前支持分别配置两个 device。

---

## 13. 队列与背压

必须给队列设置最大长度，避免 YOLO 远快于 SAM 时堆积大量图片并占满内存。

例如：

```yaml
input_queue_size: 4
detection_queue_size: 4
result_queue_size: 8
```

当 `detection_queue` 满时，YOLO worker 自动阻塞，形成背压。

不要使用无限队列。

---

## 14. 配置文件

文件：`pipelines/vision/configs/pipeline.yaml`

示例：

```yaml
yolo:
  weights: checkpoints/yolo26n_tunnel.pt
  device: cuda:0
  image_size: 1024
  conf_threshold: 0.20
  iou_threshold: 0.70

sam:
  model_type: vit_b
  checkpoint: checkpoints/sam_vit_b_01ec64.pth
  device: cuda:0
  multimask_output: false

box_postprocess:
  padding_ratio: 0.05
  min_padding_pixels: 4
  min_box_size: 2

pipeline:
  mode: async
  input_queue_size: 4
  detection_queue_size: 4
  result_queue_size: 8
  save_masks: true
  save_visualizations: true
  save_json: true

runtime:
  amp: true
  warmup_iterations: 10
  log_level: INFO
```

所有路径和阈值都必须从配置文件读取，不要硬编码。

---

## 15. 性能统计

文件：`utils/timing.py`

每张图片记录：

```text
image_read_ms
yolo_preprocess_ms
yolo_inference_ms
box_postprocess_ms
sam_image_encoder_ms
sam_prompt_decoder_ms
result_save_ms
end_to_end_ms
num_detections
```

整体统计：

```text
总图片数
总实例数
平均每张图耗时
P50 / P90 / P95 延迟
YOLO FPS
SAM FPS
端到端 FPS
GPU 峰值显存
队列平均长度
队列最大长度
空检测图片数量
失败图片数量
```

必须分别测试：

1. 同步 pipeline；
2. 异步 pipeline；
3. 单 GPU；
4. 如果条件允许，双 GPU。

不要只比较单张图延迟，还要比较批量图片吞吐量。

---

## 16. 正确性评估

需要保留以下 baseline：

```text
GT box -> SAM
YOLO26 predicted box -> SAM
```

如果有 YOLO 检测标注，还需要统计：

```text
YOLO mAP50
YOLO mAP50-95
YOLO Recall
每类 Recall
小目标 Recall
```

最终分割评估：

```text
IoU
Dice
Boundary IoU（可选）
每类 IoU
按 Small / Medium / Large 分组的 IoU
```

重点分析误差来源：

```text
YOLO漏检
YOLO框偏移
YOLO框过大
YOLO框过小
SAM在正确框下仍分割失败
```

建议在测试集额外构造误差分类：

```text
检测失败
提示框失败
分割失败
```

---

## 17. 测试要求

至少添加以下测试。

### 单元测试

```text
box裁剪是否正确
box扩张是否越界
无效框是否被过滤
空检测是否正常处理
mask尺寸是否等于原图尺寸
类别、box和mask是否一一对应
```

### 集成测试

使用 3 至 5 张小样本图像验证：

```text
同步和异步结果一致
异步运行不会死锁
worker异常后主进程可以退出
sentinel可以正确关闭整个流水线
输出文件完整
```

### 性能测试

```text
同步处理100张图
异步处理100张图
比较总耗时和吞吐量
```

---

## 18. 实现顺序

严格按以下顺序开发，不要一开始直接写复杂异步系统。

### Step 1：YOLO26 独立检测

完成：

```text
图片 -> YOLO26 -> box可视化
```

验收：

- 检测框坐标正确；
- 类别正确；
- 能处理文件夹；
- 能保存 JSON。

### Step 2：SAM 独立 box 分割

完成：

```text
图片 + 手工/GT box -> SAM -> mask
```

验收：

- 与当前 SAM box baseline 结果一致。

### Step 3：同步整合

完成：

```text
图片 -> YOLO26 box -> SAM mask
```

验收：

- mask 与 YOLO box 对应正确；
- 一张图多框时 image encoder 只运行一次。

### Step 4：加入结构化结果保存

完成：

- mask；
- 可视化；
- JSON；
- CSV；
- timing。

### Step 5：异步流水线

完成：

```text
Image Loader
 -> YOLO Worker
 -> Detection Queue
 -> SAM Worker
 -> Result Writer
```

验收：

- 不死锁；
- 不丢任务；
- 同步和异步结果一致。

### Step 6：Benchmark

比较：

```text
同步总耗时
异步总耗时
平均延迟
吞吐量
峰值显存
```

### Step 7：性能优化

仅在正确性验证完成后考虑：

- AMP；
- box batch；
- pinned memory；
- non_blocking transfer；
- CUDA stream；
- 双 GPU；
- TensorRT / ONNX；
- 更轻量 SAM。

---

## 19. 第一版暂时不要做的内容

第一版不要加入：

- YOLO 与 SAM 共享 Encoder；
- YOLO-seg mask prompt；
- 动态路由；
- speculative decoding 类比；
- 自动判断是否跳过 SAM；
- 多进程 CUDA 推理；
- 分布式推理；
- 视频跟踪；
- VLM、RAG 和 Agent；
- 修改 SAM 内部结构。

先完成一个稳定、可评估、可扩展的 baseline。

---

## 20. 最终验收标准

代码完成后应满足：

1. 可以通过命令行指定输入图片或文件夹。
2. YOLO26 输出病害类别、置信度和 box。
3. SAM 根据 YOLO box 输出原图尺寸 mask。
4. 一张图的 SAM Image Encoder 只运行一次。
5. 支持一张图多个 box。
6. 支持同步与异步两种运行模式。
7. 异步模式通过有界队列连接 YOLO worker 和 SAM worker。
8. 任何图片失败时不会导致整个任务崩溃。
9. 输出 mask、可视化、JSON、CSV 和耗时统计。
10. 异步与同步结果在数值上保持一致。
11. 提供 benchmark 脚本，证明异步流水线是否真正提升吞吐量。
12. 所有超参数均从配置文件读取。

---

## 21. 命令行接口建议

```bash
python pipelines/vision/scripts/run_single.py \
  --config pipelines/vision/configs/pipeline.yaml \
  --input data/example.jpg

python pipelines/vision/scripts/run_folder.py \
  --config pipelines/vision/configs/pipeline.yaml \
  --input-dir data/val/images \
  --output-dir outputs/yolo26_sam \
  --mode async

python pipelines/vision/scripts/benchmark_pipeline.py \
  --config pipelines/vision/configs/pipeline.yaml \
  --input-dir data/val/images \
  --modes sync async
```

---

## 22. Codex执行要求

请先检查现有仓库结构和已有 SAM 推理代码，尽量复用：

- 模型加载逻辑；
- 图像预处理；
- box prompt 推理；
- mask 后处理；
- 结果评估；
- 配置管理。

不要一次性重写整个项目。

开发过程中每完成一个阶段，都应：

1. 运行最小测试；
2. 展示修改的文件；
3. 说明接口和数据流；
4. 确认同步版本正确后再实现异步；
5. 提供一条可以直接运行的命令；
6. 避免在未验证性能前声称异步一定更快。
