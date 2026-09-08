# Tunnel Inspection Agent — 分阶段实现计划（给 Codex）

## 0. 项目目标与实现原则

目标：实现一个面向隧道巡检的对话式 Inspection Agent。

第一阶段系统不做复杂的自动调参和历史跨时段匹配。Agent 只负责：

1. 理解用户自然语言需求；
2. 结合结构化 `InspectionState` 判断是否已有可复用结果；
3. 动态选择并调用 Tool；
4. 整合 Tool 返回结果并生成自然语言回复；
5. 在多轮对话中复用已有视觉结果，避免重复执行 YOLO / SAM。

当前阶段提供 3 个 Tool：

- `vision_tool`
- `analysis_tool`
- `report_tool`

暂不实现真正的 `history_tool`。  
当前会话中的“历史”只表示已经计算过的 `VisionResult / AnalysisResult`，通过 `InspectionState` 复用。

### 核心设计原则

- **Agent 薄，Tool 厚**。
- Tool 内部采用确定性 workflow，不让 LLM 决定 YOLO / NMS / SAM 的底层执行步骤。
- 不让 Agent 自动调整 `conf / iou / imgsz / SAM` 参数。
- 不加入 YOLO confidence 是否足够、SAM 是否有效、bbox-mask 是否一致等 Agent 决策节点。
- 已经存在可复用的 `VisionResult` 时，不重复运行 Vision Tool。
- 简单问题如果 `InspectionState` 已经包含答案，Agent 直接回答，不强制调用 Tool。
- 所有 Tool 都要有明确的输入 / 输出 schema。
- Phase 1 优先使用最小 Pydantic model；不引入复杂继承体系、repository pattern 或与当前需求无关的通用抽象。
- 每个阶段都先完成代码和测试，再进入下一阶段。
- 不提前实现后续阶段功能，不做无关重构。

---

# 现有代码基线与计划结论

## 结论

整体架构方向合理：Agent 负责意图理解和编排，Vision / Analysis / Report 保持为高层 Tool，确定性的视觉步骤继续留在 Pipeline 内，多轮状态由应用层维护。

但原计划不能原样执行，主要原因如下：

1. `pipelines/vision/` 已经实现了 `YOLO（含其内部 NMS）→ 同类框合并 → bbox 后处理 → SAM → JSON / mask / 可视化落盘`。Agent 层应增加适配器，不应再实现一套视觉流程和重复 schema。
2. 当前视觉输出只有 bbox、类别、置信度、SAM predicted IoU、mask 引用和 timing；没有图像质量检测，也没有面积、长度、隧道实体位置等工程量测。没有标尺、相机标定或里程映射时，只能输出像素量和图像相对位置，不能把像素值表述成真实尺寸。
3. 当前 `pipelines/report/` 已有 Markdown 报告生成能力，应扩展输入并复用，而不是新建第二套报告实现。
4. 当前 `rag/` 是可独立运行的原型，存在独立配置、顶层导入和模型/索引初始化等耦合，不能直接假定为稳定 Tool 依赖；需要先通过 adapter 隔离，并允许 RAG 不可用时降级。
5. 当前 `llm/OpenAICompatibleClient` 只支持单次文本生成，不支持 Tool Calling、结构化输出校验和多步循环；Agent 阶段需要新增独立的编排客户端边界，并先验证所选模型/服务是否真正支持工具调用。
6. 原计划先暴露 MCP、后实现 Analysis / Report，会让 MCP 在 Phase 4 暴露未完成能力。调整为先完成三个应用 Tool，再接 MCP。
7. 仅以 `image_hash` 缓存会在模型权重或配置变化后错误复用旧结果。缓存键还必须包含视觉流水线版本指纹。
8. `InspectionState` 属于 Agent 应用层，不应整体传给 MCP Tool。MCP Tool 接收最小、可序列化的 Request，返回结构化 Result；状态更新由 Agent Runtime 负责。

## 当前可复用模块

```text
pipelines/vision/pipeline/vision_pipeline.py   # 视觉主流程
pipelines/vision/pipeline/schemas.py           # 仅限视觉进程内部的 numpy/dataclass 类型
pipelines/vision/utils/box_utils.py             # Box Merge
pipelines/vision/utils/visualization.py         # JSON、mask、可视化产物
pipelines/report/pipeline/report_pipeline.py    # 现有 Markdown 报告生成
llm/client.py + llm/prompt.py + llm/formatter.py
rag/retrieve.py                                 # 通过 adapter 可选复用
pipelines/inspection/                           # 现有非 Agent 端到端 CLI，迁移期保留
```

## 边界约定

- `pipelines/vision/pipeline/schemas.py` 的 numpy/dataclass 是内部运行时类型，不直接作为 MCP schema。
- Agent 领域 schema 必须是 JSON 可序列化类型；bbox 使用四元素数值数组，mask 使用 artifact reference，不通过 MCP 返回 numpy 数组。
- Agent 领域 schema 采用小而直接的 Pydantic model 组合；仅提取确有重复验证需求的公共值对象，不建立多层基类或 repository 层。
- MCP Server 尽量无会话状态；模型实例可以常驻，`InspectionState` 和 cache 由 Agent Runtime 持有。
- 本阶段默认单进程内存会话，不承诺进程重启恢复；跨进程持久化和跨时段 History 均不在范围内。
- Tool 失败不写入成功缓存；错误使用统一 envelope，并保留 `code / message / retryable / details`。
- LLM 只能提出 Tool Call。参数校验、调用次数上限、状态写入、缓存命中和失效均由确定性 Runtime 执行。

## 与整体架构图的对应关系

架构图的主链路保留为：

```text
用户/附件
→ Inspection Agent + Runtime
→ MCP Client
→ Tunnel Inspection MCP Server
→ Vision / Analysis / Report Tool
→ MCP Result
→ Runtime 校验并更新 InspectionState
→ Agent 生成用户回复
```

需要把图中“Tool 直接写 Structured InspectionState”理解为逻辑数据流，而不是实现上的直接写入。Tool 只返回 Result，Runtime 是 State 的唯一写入者。Tunnel Inspection Skill 是 Agent 的行为约束，不直接访问 Tool 或 State。这样可以避免 MCP Server 与会话状态耦合，也便于测试多 session 隔离。

---

# 推荐目录结构

```text
inspection_agent/
├── agent/
│   ├── agent.py
│   ├── state.py
│   ├── prompts.py
│   └── runtime.py
│
├── tools/
│   ├── vision_adapter.py
│   ├── analysis_tool.py
│   ├── report_adapter.py
│   └── rag_adapter.py
│
├── mcp/
│   └── server.py
│
├── schemas/
│   ├── common.py
│   ├── vision.py
│   ├── analysis.py
│   └── report.py
│
├── skills/
│   └── tunnel_inspection.md
│
└── tests/
│   ├── unit/
│   └── integration/

outputs/
└── agent/
```

该目录只承载 Agent、MCP、领域 contract 和现有 Pipeline 的 adapter。继续复用现有 `pipelines/`、`llm/`、`rag/`，不要复制或迁移它们。`pipelines/inspection/` 的现有 CLI 在迁移期保持可用，直到 Agent E2E 验证通过后再决定是否收口入口。

---

# Phase 0 — 依赖与能力验证

## 目标

在定义 contract 前锁定运行条件，避免到 Agent 阶段才发现协议或模型不支持。

## 需要完成

- 明确项目支持的 Python 版本；
- 固定 Pydantic v2 的具体版本，作为 Agent/MCP contract 的唯一 schema 库；
- 选择并固定 MCP Python SDK 及传输方式；本地第一版优先 stdio；
- 把 `pytest` 和必要测试依赖加入开发依赖；
- 对当前配置的 LLM endpoint 做最小能力验证：工具调用、结构化 JSON 输出、多工具连续调用；
- 若当前模型不支持原生 Tool Calling，必须在进入 Phase 7 前更换模型/endpoint，不以关键词路由冒充动态 Agent；
- 明确 artifact 根目录、允许读取的图片路径范围、最大文件大小和支持格式。

## 完成标准

记录依赖版本和能力验证结果；最小 MCP echo Tool 可被 Client 发现和调用。此阶段不接视觉模型，也不创建正式业务 Tool。

---

# Phase 1 — 定义数据结构与 Tool Contract

## 目标

先建立整个 Agent 的稳定数据契约，不接 LLM，不接 MCP，不实现复杂逻辑。

## 需要实现

### 1. `InspectionState`

使用 Pydantic v2 定义最小、直接的结构化状态。优先使用字段组合，不设计复杂继承体系、repository pattern、通用实体框架或为未来 History Tool 预留的抽象层。状态至少包含：

```text
session_id

current_image
- image_id
- image_hash
- image_path
- pipeline_fingerprint

location
- tunnel
- section
- component

current_defect_id

vision_results_by_cache_key
analysis_results_by_id
report_results_by_id

conversation_context
```

`current_image`、`location`、`current_defect_id` 和结果引用允许为空；`session_id` 必填。`conversation_context` 只保留完成指代消解所需的有界摘要或最近消息，不无限累积完整对话。

缓存键定义为：

```text
(image_sha256, pipeline_fingerprint)
```

其中 `pipeline_fingerprint` 至少覆盖 YOLO/SAM 权重标识、会改变输出的视觉配置和 schema version。`image_id` 不能只使用文件名 stem，需保证会话内唯一。切换当前图片只改变 current pointer，不删除该会话中其他图片的结果。

`defect_id` 只要求在单个 `VisionResult` 内唯一，并在该结果所属的当前会话中保持稳定，用于多轮指代、Analysis 和 Report 引用。它不是现实病害的永久 ID，也不用于判断不同日期或不同图片中的两个缺陷是否为同一病害；跨时段身份匹配留给未来 History Tool。

### 2. `VisionResult`

至少包含：

```text
image_id
image_hash

defects[]
    defect_id
    class_name
    bbox_xyxy_px
    confidence
    mask_reference
    sam_predicted_iou
    area_px
    length_px（第一版固定为 null）
    relative_position

statistics
metadata
warnings
```

`metadata` 至少包含 `schema_version / pipeline_fingerprint / image_shape / generated_at`。MCP contract 不携带原始 mask 数组，`mask_reference` 必须能在约定 artifact root 下安全解析。

第一版只稳定实现 `area_px / area_ratio / bbox_xyxy_px / relative_position`。`length_px` 保留在 contract 中但固定为 `null`，不在第一版加入近似长度算法；待 Crack length 等指标有明确的 skeleton/centerline 算法、边界定义和回归测试后再启用。

在缺少标尺或相机标定时，禁止输出平方米、厘米等物理量；`area_px` 必须标明测量定义。`relative_position` 是图像坐标或归一化区域，不等同于隧道里程位置。

### 3. `AnalysisResult`

至少包含：

```text
summary
risk_level
reasoning_summary
maintenance_advice
reinspection_advice
references
assumptions
warnings
```

`references` 使用结构化引用（来源、页码或 chunk id、可选标题），不得只保存不可追溯的自由文本。风险等级的枚举、未知状态及证据不足时的行为必须明确；检测 confidence 和 SAM predicted IoU 不直接等价于工程风险。

### 4. `ReportResult`

至少包含：

```text
markdown_path
markdown_content
source_vision_cache_key
source_analysis_ids
generated_at
```

### 5. Tool 接口

先定义 Request / Result / Error contract，不创建返回占位成功数据的假实现：

```text
VisionRequest
- image_reference
- expected_image_sha256（由 Runtime 计算）

AnalysisRequest
- vision_result
- user_question
- target_defect_ids（可选）
- location / original_image_reference（可选）

ReportRequest
- vision_result
- analysis_result（可选）
- location / user_requirements（可选）
```

要求有：

- 明确 type hints；
- 明确 docstring；
- 明确输入 / 输出类型；
- 错误类型统一；
- 所有 schema 带版本；
- Request 使用最小必要数据，不接收整个 `InspectionState`；
- State 内部可以保存规范化绝对路径，但传给 MCP 的只能是经 Runtime 登记、可在 artifact root 内解析的引用。
- contract 以满足三个 Tool 和当前会话状态为限，不为未来 History、持久化存储或多 Agent 预先建立 repository/service 基类。

## 测试

编写单元测试：

- `InspectionState` 可以正确创建；
- 可选字段为空时不报错；
- `VisionResult` 可以序列化 / 反序列化；
- `AnalysisResult` 可以序列化 / 反序列化；
- `ReportResult` 可以序列化 / 反序列化；
- 非法 bbox / confidence / 必填字段能够被正确拒绝；
- schema version、风险枚举、artifact reference 和统一错误 envelope 校验正确；
- numpy 数组或任意绝对文件路径不会泄漏到 MCP Result。

## 完成标准

```text
pytest tests/unit/test_schemas*.py
```

全部通过。

此阶段不要接 MCP、LLM、Vision Pipeline。

---

# Phase 2 — 实现 Vision Tool 封装

## 目标

用薄 adapter 把现有 `VisionPipeline.process_image()` 封装成稳定的 `vision_tool`，把内部 `SegmentationResult` 转换为 Agent `VisionResult`。不要复制 `VisionPipeline`、`YOLOWrapper`、`SAMSegmenter`、Box Merge 或输出保存逻辑。

## 固定内部流程

```text
image
→ deterministic image quality check（新增、仅产生质量指标和 warning）
→ YOLO（Ultralytics predict 内部已执行 NMS）
→ Box Merge
→ bbox postprocess
→ SAM
→ pixel metrics
→ VisionResult
```

### 注意

- 复用现有 YOLO / SAM / NMS / Box Merge 代码；不要再增加第二次 NMS。
- 不重写已经工作的模型推理逻辑。
- Box Merge 当前只保留现有第一版规则：
  - 同类别；
  - 小框 ≥95% 被大框包含；
  - 或高 IoU 重复框；
  - 合并后取最外侧 bbox。
- 参数来自 config，不由 Agent 动态修改。
- 图像质量检测第一版只做：
  - 模糊；
  - 曝光；
  - 分辨率。
- 质量阈值来自 config，指标、阈值和 warning 写入结果；在阈值尚未用真实数据校准前默认不阻断推理。
- 不做遮挡判断。
- 不让 VLM 判断图像质量。
- 图像读取失败、格式不支持等硬错误与“可能模糊/曝光异常”等 warning 分开处理。
- 面积第一版只计算 mask 像素面积和占图比例；`length_px` 第一版无条件保持 `null`，Vision Tool 不尝试用 bbox 长边、轮廓周长等值代替病害长度。
- adapter 必须把现有 `SegmentationResult.error` 转换为失败 envelope，失败结果不得伪装成成功的空检测。
- mask、JSON、可视化等路径统一转换为受控 artifact reference，禁止客户端指定任意输出路径。

## Tool 输出

统一返回 `VisionResult`。

## 测试

### 单元测试

Tool adapter 层 mock `VisionPipeline`；现有 Pipeline 回归层再 mock YOLO / SAM：

- 正常输入能生成 `VisionResult`；
- detector（其内部已完成 NMS）的输出能传入 Box Merge；
- Box Merge 结果能传入 SAM；
- metrics 正确写入结果；
- 模糊、曝光、分辨率的边界值能产生确定的指标和 warning；
- 模型异常时返回统一错误；
- Pipeline 返回 `error` 时不会缓存为成功结果；
- 无标定信息时不会输出物理尺寸；
- 所有病害的 `length_px` 均为 `null`，且不会由 bbox 或轮廓指标隐式填充；
- Tool Result 可完整 JSON round-trip。

### Box Merge 回归测试

至少覆盖：

1. 95% containment → 合并；
2. 低于 containment threshold → 不合并；
3. 高 IoU 同类别 → 合并；
4. 不同类别 → 不合并；
5. 完全包含时 merged bbox 等于外层 bbox。

### 集成测试

如果现有测试图片可用：

```text
real image
→ vision_tool
→ VisionResult
```

检查返回 schema 完整，不要求在测试里硬编码精确模型指标。

## 完成标准

Vision Tool 可以独立运行，Agent 尚未接入。

---

# Phase 3 — 实现结构化 InspectionState 与 VisionResult Cache

## 目标

实现当前会话中的结果复用。

这不是跨时段 History Tool，而是应用层结果缓存。

## 核心逻辑

### 第一次处理图片

```text
image
→ compute image hash
→ compute pipeline fingerprint
→ cache key miss
→ vision_tool
→ save VisionResult into InspectionState
```

### 同一图片再次出现

```text
image
→ compute image hash
→ compute pipeline fingerprint
→ cache key hit
→ reuse existing VisionResult
→ 不再运行 YOLO / SAM
```

### 多轮追问

如果用户继续针对当前图片提问，并且问题只依赖已有 `VisionResult`：

```text
InspectionState
→ Agent 直接读取
→ 不调用 Vision Tool
```

## 实现要求

提供明确方法，例如：

```python
state.has_vision_result(image_hash, pipeline_fingerprint)
state.get_vision_result(image_hash, pipeline_fingerprint)
state.set_vision_result(...)
```

不要把缓存逻辑散落在 Agent 各处。Phase 3 可用一个不依赖 LLM 的 cache coordinator 测试“查缓存 → 调 Tool → 写 State”；不要提前实现 Phase 7 Agent。`set_vision_result` 只接受成功且 schema 合法的结果，并以原子方式更新结果表和 current pointer。

Analysis 和 Report 也必须记录其来源版本。切换图片或视觉结果版本后，旧 Analysis / Report 可以保留用于审计，但不得作为当前图片结果继续回答；重新分析后，基于旧 Analysis 的 Report 标记为 stale。

`current_defect_id` 始终只能指向当前 `VisionResult` 中存在的 `defect_id`。切换当前图片或 pipeline fingerprint 时必须清空该指针，之后只有在用户重新明确目标后才能设置；不得尝试用类别、bbox 或相似度把它自动映射成另一图片或另一时段的病害。

## 测试

必须测试：

1. 第一次请求调用一次 `vision_tool`；
2. 第二次相同图片不再次调用；
3. 不同图片 hash 会重新调用；
4. 当前图片切换后 state 正确更新；
5. 已有 VisionResult 可被后续查询；
6. cache 数据不会误关联到另一张图片；
7. 同一图片但 pipeline fingerprint 不同会重新调用；
8. 失败结果不进入成功缓存；
9. 切换回之前图片时能恢复该图片结果；
10. 新视觉/分析结果会正确使下游派生结果失效；
11. 切换图片或视觉版本会清空 `current_defect_id`，不会自动进行跨图病害匹配；
12. `defect_id` 只需在所属 VisionResult 内唯一，不要求跨图片或跨时段全局唯一。

使用 mock / spy 验证 Vision Tool 调用次数。

## 完成标准

相同图片重复请求时：

```text
vision_tool call count == 1
```

---

# Phase 4 — 实现 Analysis Tool

## 目标

实现灵活的专业分析 Tool，但不强制生成报告。该 Tool 是应用能力，先在进程内可测试；MCP 暴露留到 Phase 6。

## 输入

```text
AnalysisRequest
- VisionResult 快照或其受控引用
- 用户问题
- target_defect_ids（可选）
- location / 相关会话上下文（可选）
- original_image_reference（可选）
```

## 输出

`AnalysisResult`

## 功能与边界

- 支持严重程度解释、风险排序、维修建议和复检建议；
- `AnalysisResult` 必须记录它所依据的 vision cache key、目标 defect id 和用户问题；
- 原图、bbox crop 或 mask 只有在所选模型支持视觉输入且确有必要时才传入；纯文本模型不得被描述成多模态模型；
- RAG 通过 `rag_adapter` 注入，不直接依赖当前 `rag/chat.py`；adapter 负责包内导入、延迟初始化、超时和结果转换；
- RAG 不可用或无命中时允许降级，但必须在 warnings / references 中如实反映；
- 领域规范结论必须能追溯到引用；没有依据时输出 unknown 或人工复核建议；
- 结构化输出使用 API 支持的 schema/JSON 模式并做本地校验，校验失败只做有限次数修复，不用字符串关键词解析充当 contract。

### 第一阶段限制

- 不实现真正跨时段 History；
- 不自动调 Vision 参数；
- 不自动重新运行 Vision Tool；
- 不把低 confidence 直接判为无效病害；
- 不强制输出 Markdown；
- 不根据 bbox 或 mask 像素量臆测真实工程尺寸、成因或结构安全结论。

## 测试

mock LLM / RAG：

- 输入合法 VisionResult 可以得到通过 schema 校验的 AnalysisResult；
- 没有 RAG 结果仍能降级返回，并带 warning；
- 缺少 VisionResult 时返回明确错误；
- 不会修改 VisionResult；
- 引用与实际检索结果对应；
- 非法 LLM 输出不会进入 State；
- 视觉结果版本或 target defect 不匹配时拒绝复用。

## 完成标准

Analysis Tool 可独立完成可追溯的“解释 / 风险分析”，不生成正式报告。

---

# Phase 5 — 实现 Report Tool Adapter

## 目标

复用并扩展现有 `pipelines/report/`，将正式报告和普通对话回答彻底分开。只有用户明确要求正式报告或可保存文档时才调用。

## 输入

不要把整个 `InspectionState` 传给 Tool，而由 Agent Runtime 构造最小快照：

```text
ReportRequest
- VisionResult
- AnalysisResult（可选）
- location（可选）
- 用户报告要求
```

## 输出 Markdown

建议结构：

```markdown
# 隧道巡检与运维报告

## 1. 巡检基本信息

## 2. 病害检测结果

## 3. 病害统计

## 4. 风险分析

## 5. 维修建议

## 6. 复检建议

## 7. 维修工单内容
```

当前阶段不真正创建外部工单，只生成工单内容。现有 `ReportPipeline`、prompt 和 formatter 应优先演进；确保旧的“检测 JSON → 报告”CLI 在迁移期间仍可工作，或明确记录兼容性变更。

报告必须区分模型检测、知识库依据、推断和待人工确认项。缺少 AnalysisResult 时默认生成基础检测报告并明确风险分析未完成；若用户明确要求风险结论，返回需要先分析的可处理错误，由 Agent 决定是否调用 Analysis Tool。

文件写入限制在配置的 report artifact root 下；服务端生成安全文件名和唯一版本，避免路径穿越、无提示覆盖及不同 session 同名冲突。

## 测试

- 有 VisionResult + AnalysisResult 时成功生成 Markdown；
- 缺少 AnalysisResult 时按上述语义生成基础报告或返回明确错误；
- 输出文件位于受控目录且存在；
- Markdown 关键章节存在；
- 不修改输入对象；
- 同名图片/重复生成不会静默覆盖；
- ReportResult 记录来源版本，旧 Analysis 不能误用于新 VisionResult；
- 用户提供的文件名或路径不能逃逸 artifact root。

## 完成标准

`report_tool` 返回合法 `ReportResult`，且 `.md` 文件可打开，现有报告入口的兼容策略已有测试或说明。

---

# Phase 6 — 实现 MCP Server 与 Tool 暴露

## 目标

三个应用 Tool 均完成后，再通过 MCP 暴露给 Agent。

当前暴露：

```text
vision_tool
analysis_tool
report_tool
```

## Tool Description 要求

- `vision_tool`：分析隧道图像并返回结构化视觉结果和像素级量测；没有标定时不承诺物理尺寸。
- `analysis_tool`：基于 VisionResult、用户问题和可选领域知识进行可追溯分析。
- `report_tool`：根据 VisionResult、可选 AnalysisResult、位置和用户要求生成正式 Markdown 报告。

## 要求

- 每个 Tool 有稳定 name、description、input schema 和 output schema；
- 不把内部 YOLO / SAM 子步骤暴露成 MCP Tool；
- 不向 Tool 传递整个 `InspectionState`；
- MCP 边界只传 JSON 可序列化数据和受控 artifact reference；
- Server 校验输入路径/引用、大小、超时和错误映射；
- 模型可以在 Server 内惰性加载并复用，但会话状态和缓存由 Agent Runtime 管理；
- 日志不得记录图片二进制、密钥或完整敏感对话。

## 测试

测试 MCP 层：

- 可以发现 3 个 Tool；
- Tool schema 正确；
- Tool 参数错误时能返回明确错误；
- MCP 调用 `vision_tool` 可以得到合法 `VisionResult`；
- mock 下测试 `analysis_tool` / `report_tool` 调用路径；
- Result 可以跨 MCP JSON round-trip；
- 非法 artifact reference 和超时得到稳定错误；
- Server 本身不保存或串用两个 session 的 InspectionState。

## 完成标准

MCP Client 能发现并成功调用 Tool。

---

# Phase 7 — 实现 Inspection Agent 动态 Tool Calling

## 目标

最后再实现真正的 Agent。

Agent 不使用写死的：

```python
if "报告" in prompt:
    ...
```

而是通过：

```text
System Prompt
+ Tunnel Inspection Skill
+ Tool Description
+ InspectionState
+ 用户 Prompt
```

动态决定：

- 是否需要 Tool；
- 调用哪个 Tool；
- 是否复用已有结果；
- Tool 调用顺序；
- 是否直接根据 State 回答。

## 典型行为

### Case 1

用户：

```text
帮我检测这张图。
```

预期：

```text
vision_tool
→ save VisionResult
→ answer
```

### Case 2

用户：

```text
这个水渍有多大？
```

已有 VisionResult。

预期：

```text
不调用 Tool
→ 直接从 InspectionState 回答
```

### Case 3

用户：

```text
这个水渍严重吗？
```

预期：

```text
reuse VisionResult
→ analysis_tool
→ save AnalysisResult
→ answer
```

### Case 4

用户：

```text
整理成一份正式巡检报告。
```

预期：

```text
reuse VisionResult
reuse AnalysisResult
→ report_tool
→ answer
```

### Case 5

用户：

```text
检测一下这张图，然后分析风险并生成报告。
```

预期由 Agent 自己规划：

```text
vision_tool
→ analysis_tool
→ report_tool
```

不能为这句话单独硬编码固定 route。

## Agent Runtime 的确定性职责

LLM 负责提出下一步意图，Runtime 负责执行和守卫：

- 从用户附件建立受控 image/artifact reference，并计算内容 hash；
- 只向模型提供当前任务所需的 State projection，不把全部缓存和任意本地路径放进 prompt；
- 在真正调用 Vision Tool 前再次检查 `(image_sha256, pipeline_fingerprint)` cache；
- 校验 Tool name、参数 schema、结果 schema 及结果与当前 image/defect 的关联；
- 成功后更新 State，失败时保持上一份有效状态；
- 设置单轮最大 Tool 调用次数和总超时，检测重复调用，禁止无限循环；
- 对只依赖结构化计数/尺寸的简单问题，从 State 构造事实后再生成回答；LLM 不自行重算指标；
- 对“这个 / 它 / 最大的”等指代，只解析到当前 `VisionResult` 中、当前会话可引用的 `defect_id`。无法唯一解析时追问，不任意选择；
- 报告生成前检查 Vision / Analysis 的来源版本，避免使用 stale 派生结果。

## Tunnel Inspection Skill

Skill 中至少写明：

- 已有 VisionResult 时不要重复运行 Vision Tool；
- 能直接从 InspectionState 回答的问题不要调用 Tool；
- 用户要求病害解释 / 风险时使用 Analysis Tool；
- 用户明确要求正式文档时使用 Report Tool；
- 不编造不存在的模型结果；
- 不修改确定性的 Vision Pipeline 参数；
- Tool 失败时先读取错误信息，再决定追问用户或返回错误；
- 没有图片或当前图片引用时，不得调用 Vision Tool 猜测路径；
- 没有标定时，只能回答像素面积、占图比例或相对位置；
- 工程风险、规范和维修结论必须区分“检测事实 / 有引用的依据 / 推断 / 待人工确认”。

## 测试

### Agent routing tests

全部使用 mocked Tools，不运行真实模型。

验证：

1. 图像检测问题 → Vision；
2. VisionResult 已存在 → 不重复 Vision；
3. 简单追问 → zero tool call；
4. 风险问题 → Analysis；
5. 报告问题 → Report；
6. 一次复杂 Prompt → 能组合多个 Tool；
7. Tool 返回错误 → Agent 能正确处理；
8. 多轮上下文中的“这个 / 它 / 刚才那个水渍”能够关联 `current_defect_id`；
9. 指代存在歧义时追问，不误绑 defect；
10. 切换图片后不会把旧 `defect_id` 映射或沿用到新 VisionResult；
11. 重复 Tool Call、超时或非法参数被 Runtime 截止；
12. Tool 成功后才更新 State，失败不会破坏已有有效结果；
13. stale Analysis / Report 不会用于当前视觉版本；
14. 不支持 Tool Calling 或返回伪 Tool JSON 的模型不能绕过协议校验。

检查 Tool call 数量、顺序和参数。

## 完成标准

Agent 能完成多轮工具编排，同时避免重复计算。

---

# Phase 8 — End-to-End Integration Test

## 目标

验证完整系统，而不是增加新功能。

## 测试分层

- 默认 CI：使用 fake/scripted LLM、mock 模型和临时 artifact 目录，验证 Agent Runtime ↔ MCP Client ↔ MCP Server 的真实协议链路；
- 可选模型集成测试：使用固定测试图片、真实权重和可用设备，使用 marker 与默认 CI 隔离；
- 可选在线 LLM smoke test：只验证当前 endpoint 的 Tool Calling 兼容性，不作为每次提交的强制测试。

仓库当前没有正式 tests 目录，`requirements.txt` 中 pytest 也仍是注释项，因此 Phase 0 必须先补齐测试基础。真实模型测试不得假设开发机一定有 CUDA，设备选择沿用现有配置/降级策略。

## 测试场景

使用一张固定测试图片：

### Round 1

```text
用户：检测这张隧道图片。
```

验证：

```text
Vision Tool called once
VisionResult saved
```

### Round 2

```text
用户：一共有几个水渍？
```

验证：

```text
Vision Tool not called again
answer from State
```

### Round 3

```text
用户：其中最大的严重吗？
```

验证：

```text
Analysis Tool called
Vision Tool not called
AnalysisResult saved
```

### Round 4

```text
用户：生成一份巡检报告。
```

验证：

```text
Report Tool called
Vision Tool not called
Markdown generated
```

## 额外验证

- Agent 多轮 session 不丢失 state；
- 新 session 不读取旧 session state；
- Tool failure 不导致无限重试；
- 最大 Tool 调用次数有限制；
- 每次 Tool 调用有日志；
- 结果可序列化；
- MCP 进程重启或断开时返回明确错误，不污染 State；
- 两个并行 session 的 current image、defect 和派生结果互不串用；
- artifact 引用均位于允许根目录；
- 报告引用的视觉和分析版本与当前 State 一致。

---

# 当前阶段明确不做

Codex 不要提前实现以下内容：

```text
真实跨时段 History Tool
跨日期病害匹配
自动修改 YOLO conf
自动修改 NMS threshold
自动调整 imgsz
自动修改 SAM 参数
自动 retry Vision Pipeline
通过 VLM 判断 SAM 是否有效
检测 / 分割一致性判断
自动维修工单提交
复杂人工复检 Workflow
长期 Memory / Vector Memory
多 Agent
```

这些功能后续按需要独立增加。

---

# 对 Codex 的执行要求

每次只实现一个 Phase。

每个 Phase 的工作流程：

1. 先检查当前代码结构和已有实现；
2. 给出本阶段文件修改计划；
3. 只实现当前阶段；
4. 同时新增 / 修改对应测试；
5. 运行相关测试；
6. 修复直到测试通过；
7. 输出：
   - 修改文件列表；
   - 核心设计说明；
   - 测试命令；
   - 测试结果；
   - 当前仍未实现的内容；
8. 等待确认后再进入下一 Phase。

不要一次性生成所有阶段代码。
不要为了未来功能过度抽象。
优先保持接口简单、可测试、可替换。
