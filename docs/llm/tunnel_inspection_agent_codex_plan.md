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
- 每个阶段都先完成代码和测试，再进入下一阶段。
- 不提前实现后续阶段功能，不做无关重构。

---

# 推荐目录结构

```text
inspection_agent/
├── agent/
│   ├── agent.py
│   ├── state.py
│   ├── prompts.py
│   └── tool_router.py
│
├── tools/
│   ├── vision_tool.py
│   ├── analysis_tool.py
│   └── report_tool.py
│
├── mcp/
│   └── server.py
│
├── schemas/
│   ├── vision.py
│   ├── analysis.py
│   └── report.py
│
├── skills/
│   └── tunnel_inspection.md
│
├── tests/
│   ├── unit/
│   └── integration/
│
└── outputs/
```

如果现有仓库已经有明确目录结构，优先复用现有结构，不要为了匹配上面的示例进行大规模迁移。

---

# Phase 1 — 定义数据结构与 Tool Contract

## 目标

先建立整个 Agent 的稳定数据契约，不接 LLM，不接 MCP，不实现复杂逻辑。

## 需要实现

### 1. `InspectionState`

使用 dataclass / Pydantic model 定义结构化状态，至少包含：

```text
session_id

current_image
- image_id
- image_hash
- image_path

location
- tunnel
- section
- component

current_defect

vision_result
analysis_result
report_result

conversation_context
```

字段允许为空。

### 2. `VisionResult`

至少包含：

```text
image_id
image_hash

defects[]
    class_name
    bbox
    confidence
    mask / mask_path / mask_reference
    predicted_iou
    area
    length
    position

statistics
metadata
```

### 3. `AnalysisResult`

至少包含：

```text
summary
risk_level
reasoning_summary
maintenance_advice
reinspection_advice
references
```

### 4. `ReportResult`

至少包含：

```text
markdown_path
markdown_content
```

### 5. Tool 接口

先定义接口，不需要真实实现全部功能：

```python
vision_tool(...)
analysis_tool(...)
report_tool(...)
```

要求有：

- 明确 type hints；
- 明确 docstring；
- 明确输入 / 输出类型；
- 错误类型统一。

## 测试

编写单元测试：

- `InspectionState` 可以正确创建；
- 可选字段为空时不报错；
- `VisionResult` 可以序列化 / 反序列化；
- `AnalysisResult` 可以序列化 / 反序列化；
- `ReportResult` 可以序列化 / 反序列化；
- 非法 bbox / confidence / 必填字段能够被正确拒绝。

## 完成标准

```text
pytest tests/unit/test_schemas*.py
```

全部通过。

此阶段不要接 MCP、LLM、Vision Pipeline。

---

# Phase 2 — 实现 Vision Tool 封装

## 目标

把现有视觉 Pipeline 封装成一个稳定的 `vision_tool`。

## 固定内部流程

```text
image
→ image quality check
→ YOLO
→ NMS
→ Box Merge
→ SAM
→ visual metrics
→ VisionResult
```

### 注意

- 复用现有 YOLO / SAM / NMS / Box Merge 代码。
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
- 不做遮挡判断。
- 不让 VLM 判断图像质量。

## Tool 输出

统一返回 `VisionResult`。

## 测试

### 单元测试

mock YOLO / SAM：

- 正常输入能生成 `VisionResult`；
- NMS 后结果能传入 Box Merge；
- Box Merge 结果能传入 SAM；
- metrics 正确写入结果；
- 模型异常时返回统一错误。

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
→ cache miss
→ vision_tool
→ save VisionResult into InspectionState
```

### 同一图片再次出现

```text
image
→ compute image hash
→ cache hit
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
state.has_vision_result(image_hash)
state.get_vision_result(image_hash)
state.set_vision_result(...)
```

不要把缓存逻辑散落在 Agent 各处。

## 测试

必须测试：

1. 第一次请求调用一次 `vision_tool`；
2. 第二次相同图片不再次调用；
3. 不同图片 hash 会重新调用；
4. 当前图片切换后 state 正确更新；
5. 已有 VisionResult 可被后续查询；
6. cache 数据不会误关联到另一张图片。

使用 mock / spy 验证 Vision Tool 调用次数。

## 完成标准

相同图片重复请求时：

```text
vision_tool call count == 1
```

---

# Phase 4 — 实现 MCP Server 与 Tool 暴露

## 目标

通过 MCP 将三个 Tool 暴露给 Agent。

当前暴露：

```text
vision_tool
analysis_tool
report_tool
```

## Tool Description 要求

### `vision_tool`

作用：

> 分析隧道图像并返回结构化视觉结果，包括病害类别、bbox、mask、confidence、面积、长度和位置等信息。

### `analysis_tool`

作用：

> 基于已有 VisionResult、原始图像、用户问题以及可选领域知识，对病害进行解释、严重程度和风险分析，并返回结构化 AnalysisResult。

### `report_tool`

作用：

> 根据当前 InspectionState 中已有的 VisionResult、AnalysisResult 和用户要求生成正式巡检与运维 Markdown 报告。

## 要求

- 每个 Tool 有明确 name；
- description；
- input schema；
- output schema；
- 不把内部 YOLO / SAM 子步骤暴露成 MCP Tool；
- MCP 只暴露高层能力。

## 测试

测试 MCP 层：

- 可以发现 3 个 Tool；
- Tool schema 正确；
- Tool 参数错误时能返回明确错误；
- MCP 调用 `vision_tool` 可以得到合法 `VisionResult`；
- mock 下测试 `analysis_tool` / `report_tool` 调用路径。

## 完成标准

MCP Client 能发现并成功调用 Tool。

---

# Phase 5 — 实现 Analysis Tool

## 目标

实现灵活的专业分析 Tool，但不强制生成报告。

## 输入

```text
VisionResult
原始图片（可选）
用户问题
InspectionState 中相关上下文
RAG context（如果当前项目已有）
```

## 输出

`AnalysisResult`

## 功能

支持类似问题：

```text
这个水渍严重吗？
为什么判断为高风险？
这几个病害哪个更值得优先处理？
这个裂缝可能需要什么维修措施？
```

内部可以：

```text
VisionResult
+ 原图 / bbox / mask
→ Multimodal Model
→ RAG
→ 风险 / 病害分析
→ AnalysisResult
```

### 第一阶段限制

- 不实现真正跨时段 History；
- 不自动调 Vision 参数；
- 不自动重新运行 Vision Tool；
- 不把低 confidence 直接判为无效病害；
- 不强制输出 Markdown。

## 测试

### Unit

mock VLM / RAG：

- 输入合法 VisionResult 可以得到 AnalysisResult；
- 没有 RAG 结果仍能返回结构化结果；
- 缺少 VisionResult 时返回明确错误；
- 不会修改 VisionResult。

### Prompt / schema test

检查 LLM 输出必须符合 AnalysisResult schema。

## 完成标准

Analysis Tool 可以独立完成“解释 / 风险分析”，不生成正式报告。

---

# Phase 6 — 实现 Report Tool

## 目标

正式报告和普通对话回答彻底分开。

只有用户明确要求报告时才调用。

## 输入

优先读取 `InspectionState`：

```text
VisionResult
AnalysisResult
location
用户要求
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

当前阶段不真正创建外部工单，只生成工单内容。

## 测试

- 有 VisionResult + AnalysisResult 时成功生成 Markdown；
- 缺少 AnalysisResult 时可以根据现有数据生成基础报告，或明确要求补分析；
- 输出文件存在；
- Markdown 关键章节存在；
- 不修改原始 State；
- 文件名安全、可重复生成。

## 完成标准

`report_tool` 返回合法 `ReportResult`，且 `.md` 文件可打开。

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

## Tunnel Inspection Skill

Skill 中至少写明：

- 已有 VisionResult 时不要重复运行 Vision Tool；
- 能直接从 InspectionState 回答的问题不要调用 Tool；
- 用户要求病害解释 / 风险时使用 Analysis Tool；
- 用户明确要求正式文档时使用 Report Tool；
- 不编造不存在的模型结果；
- 不修改确定性的 Vision Pipeline 参数；
- Tool 失败时先读取错误信息，再决定追问用户或返回错误。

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
8. 多轮上下文中的“这个 / 它 / 刚才那个水渍”能够关联 current_defect。

检查 Tool call 数量、顺序和参数。

## 完成标准

Agent 能完成多轮工具编排，同时避免重复计算。

---

# Phase 8 — End-to-End Integration Test

## 目标

验证完整系统，而不是增加新功能。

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
- 结果可序列化。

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
