你这个问题提得对，我前面的设计有一点混淆了：
# LLM-based Tunnel Inspection Report Pipeline

## 目标

基于已有 YOLO + SAM 病害检测系统，引入 LLM 模块生成自动化隧道巡检报告。

第一阶段不实现 Agent、RAG 和本地 vLLM。

目标完成：

YOLO Detector
        ↓
SAM Segmenter
        ↓
Vision Pipeline
        ↓
JSON Result
        ↓
Report Pipeline
        ↓
LLM API
        ↓
Markdown Report


---

# 1. Pipeline结构调整

当前pipeline主要负责YOLO+SAM推理。

需要拆分为三个pipeline：

```

pipelines/

├── vision/pipeline/vision_pipeline.py
│   # YOLO + SAM视觉检测流程
│   # 输入图片并输出检测JSON
│
├── report/pipeline/report_pipeline.py
│   # 根据检测JSON调用LLM生成Markdown报告
│
└── inspection/pipeline/inspection_pipeline.py
    # 总入口，串联vision和report

```
现有的pipeline应该就是vision_pipeline

职责：

## vision_pipeline

负责：

Image
→ YOLO
→ bbox
→ SAM
→ mask
→ detection JSON


输出：

包含：

- image_id
- image_shape
- class_name
- confidence
- bbox
- sam_predicted_iou
- mask_path等


---

## report_pipeline

负责：

Detection JSON
→ 数据整理
→ LLM调用
→ 生成运维报告


流程：

JSON
↓
formatter
↓
LLM API
↓
Markdown report


---

## inspection_pipeline

负责完整闭环：

输入：图片

执行：

1. 调用vision_pipeline获取检测结果
2. 调用report_pipeline生成报告

输出：

- JSON检测结果
- Markdown巡检报告


---

# 2. 新增llm模块

新增：

```

llm/

├── **init**.py
├── client.py
├── formatter.py
└── prompt.py

````


## client.py

负责：

- LLM API调用
- 管理API配置
- 发送请求
- 获取模型输出


要求：

- 使用OpenAI-compatible API格式
- 不绑定具体模型


配置：

```yaml
llm:
  provider: openai
  api_base: ""
  model: ""
  temperature: 0.2
````

未来切换vLLM：

只修改：

* api_base
* model

无需修改pipeline逻辑。

---

## formatter.py

负责：

读取 vision_pipeline 输出的检测结果 JSON，并转换为适合 LLM 分析的结构化输入。

主要功能：

1. 删除无关字段

去除 LLM 不需要的信息，例如：

- inference timing
- image path
- mask path
- instance id 等


2. 增加统计信息

根据检测结果生成更高层次的病害信息，例如：

- 各类别病害数量
- 病害分布统计
- 病害面积占比（后续支持）
- 重点病害实例


3. 转换数据格式

将原始视觉检测结果转换为 LLM 易理解的结构。

输入：

```json
{
  "image_id":"H1_38",
  "segments":[
    {
      "class_name":"Crack",
      "confidence":0.29,
      "bbox":[x1,y1,x2,y2],
      "sam_predicted_iou":0.65
    }
  ]
}

输出：

{
  "image_id":"H1_38",
  "summary":{
    "Crack":1,
    "Water_stain":0
  },
  "defects":[
    {
      "type":"Crack",
      "confidence":0.29,
      "sam_quality":0.65,
      "bbox":[x1,y1,x2,y2]
    }
  ]
}

后续可扩展：

mask面积计算
病害占图比例
严重程度评估
人工复核建议

---

## prompt.py

管理：

* system prompt
* report prompt

System Prompt:

```
你是一名隧道工程运维专家。
根据视觉检测结果生成专业巡检报告。
```

输出要求：

Markdown格式：

包括：

1. 检测概况
2. 病害统计
3. 重点病害分析
4. 风险评估
5. 运维建议

---

# 3. Report Pipeline输出

保存：

```
outputs/reports/

├── H1_38_report.md
```

示例：

```
# 隧道检测报告

## 病害统计

Crack: 1
Water stain: 1


## 风险分析

...


## 运维建议

...
```

---

# 4. 调用入口

新增：

```
pipelines/report/scripts/generate_report.py
```

功能：

1. 读取vision pipeline JSON
2. 调用report_pipeline
3. 生成Markdown报告

示例：

```bash
python pipelines/report/scripts/generate_report.py \
--input outputs/result.json
```

---

# 5. 第一阶段不实现

暂不实现：

* Agent
* Tool calling
* RAG
* vLLM部署
* 多模型调度

先完成：

YOLO + SAM + LLM报告闭环。

---

# 6. 后续扩展

## vLLM支持

保持：

llm/client.py

接口不变。

将：

OpenAI API

替换为：

本地vLLM OpenAI-compatible server。

## RAG支持

在report_pipeline中增加：

RAG模块。

流程：

Detection Result
↓
RAG查询规范
↓
LLM生成维修建议

## Agent支持

增加：

agent/

负责：

* 是否调用YOLO
* 是否调用SAM
* 是否重新采集图片
* 是否查询历史数据库
* 是否进行跨时段分析
* 是否触发人工复核

LLM作为Agent推理核心。

````

---

这个结构会更符合你后面想发展的方向：

```text
yolo_detector/
      ↓
sam_defect/
      ↓
vision_pipeline

rag/
      ↓
knowledge

llm/
      ↓
reasoning

report_pipeline
      ↓

agent/
      ↓
orchestration
````

以后加 Agent 时，不需要重构，只是在 `inspection_pipeline` 上面再套一层控制逻辑。你现在这样拆是更接近真正 AI System 工程结构的。


最终结构推荐
project_root/
│
├── pipelines/
│   │
│   ├── vision/
│   │   ├── configs/
│   │   ├── models/
│   │   ├── outputs/
│   │   ├── pipeline/
│   │   ├── scripts/
│   │   ├── utils/
│   │   └── __init__.py
│   │
│   ├── report/
│   │   ├── configs/
│   │   ├── pipeline/
│   │   ├── scripts/
│   │   ├── utils/
│   │   └── __init__.py
│   │
│   └── inspection/
│       ├── configs/
│       ├── pipeline/
│       ├── scripts/
│       ├── utils/
│       └── __init__.py
│
├── yolo_detector/
├── sam_defect/
├── llm/
├── rag/
├── outputs/
└── scripts/

现在的scripts/里的代码文件应该基本都属于sam_defect 所以先都移动到sam_defect/scripts下面
