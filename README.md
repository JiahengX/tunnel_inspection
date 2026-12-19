方法一相比微调sam3的优势
1. 微调的话病害会互相干扰，例如把物资误判成漏水，可以提高准确率
2. 标签类别不平衡，该方法可以让模型强行关注少数类别，用task=“Water stain”等
3. 工程需求，实际需求时今天差裂缝，明天查漏水，只跑一个task更灵活省力

## 数据与外部存储

仓库根目录的 `data`、`outputs`、`checkpoints` 分别链接到 `../tunnel_storage/data`、`../tunnel_storage/outputs` 和 `../checkpoints`。当前原始图像与 LabelMe 标注位于 `data/current/data`，固定的数据划分位于 `data/current/splits`。历史数据和划分位于 `data/archive`。

三分类数据生成命令见 [YOLO Detector](yolo_detector/README.md#prepare-the-dataset)。

P2 mapped + 四尺度 LFP 的动态 Snake + Spiral 残差消融实验见 [训练、统一置信度扫描与 Router 分析](yolo_detector/README.md#dynamic-mixed-sfs)。

## Inspection Agent CLI

激活本地 Agent 环境并配置 DeepSeek：

```bash
source .venv/bin/activate
export DEEPSEEK_API_KEY="your-key"
```

单次运行：

```bash
python -m inspection_agent \
  --image data/current/data/H8_4.jpg \
  --prompt "检测这张图片并分析风险"
```

交互运行：

```bash
python -m inspection_agent
```

交互命令包括 `/image <路径>`、`/state`、`/help` 和 `/quit`。如果真实
YOLO/SAM 位于另一个 conda 环境，通过其 Python 解释器启动 MCP Server：

```bash
python -m inspection_agent --mcp-python /absolute/path/to/conda/env/bin/python
```

当前 Vision 配置使用 `cuda:0`；没有 CUDA 的机器应指定可运行该配置的 GPU 环境，
不要在本地 Agent `.venv` 中重复安装重量级视觉依赖。
