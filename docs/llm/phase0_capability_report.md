# Phase 0 运行基线与能力验证记录

记录日期：2026-09-08

## 固定运行基线

| 项目 | 决定 |
|---|---|
| Python | CPython 3.11；仓库根目录 `.python-version` 固定 minor version |
| Schema | Pydantic 2.13.5 |
| MCP SDK | MCP Python SDK 2.2.0 |
| MCP transport | 本地第一版使用 stdio；测试同时覆盖 in-memory 与真实 stdio subprocess |
| OpenAI-compatible SDK | openai 3.8.0 |
| YAML | PyYAML 6.0.3 |
| Test runner | pytest 9.1.1 |

选择 Python 3.11 是因为仓库已经使用 `X | Y` 等现代类型写法，同时避开本机系统 Python 3.9。MCP SDK v2 最低要求 Python 3.10；项目统一提高到 3.11，避免继续支持已不符合仓库源码基线的 3.9。

依赖文件：

- `requirements-agent.txt`：Agent/MCP/LLM 的轻量运行依赖；
- `requirements-dev.txt`：Phase 0 测试依赖；
- `requirements.txt`：完整视觉项目依赖，并引用 Agent 依赖。

## Artifact 策略

默认策略由 `inspection_agent.artifact_policy.ArtifactPolicy.repository_default()` 提供：

- Agent artifact root：`outputs/agent/`；
- 允许读取图片：`data/`、`outputs/agent/uploads/`；
- 最大图片大小：25 MiB；
- 支持格式：`.jpg / .jpeg / .png / .bmp / .tif / .tiff / .webp`；
- 所有 artifact reference 必须是相对于 artifact root 的路径；
- 使用规范化路径检查阻止 `..` 和 symlink 路径逃逸。

Phase 0 只定义并测试边界，不读取图片内容，也不创建 Vision Tool。

## MCP 验证

实现内容：

- 仅暴露非业务 `echo` Tool 的最小 MCP Server；
- in-memory Client 验证 Tool discovery 和结构化返回；
- stdio Client 启动真实子进程，验证协议协商、Tool discovery 和调用。

运行命令：

```bash
python -m inspection_agent.phase0.check_mcp_stdio
```

当前状态：**通过**。

```text
Python 3.11.15
transport=stdio
protocol_version=2026-07-28
tools=[echo]
echo.message=phase0-ok
```

本机系统 Python 仍为 3.9.6；Agent/MCP 开发和测试统一使用项目根目录 `.venv`，未修改现有 conda 环境。

## LLM endpoint 验证

探针验证以下三项能力：

1. 原生 function/tool call；
2. DeepSeek Chat Completions 的 `json_object` 输出，并使用本地 Pydantic 做严格 schema 校验；
3. 连续两轮 Tool Call，并在 Tool Result 后生成最终回答。

当前 `deepseek-chat` 的 Chat Completions 接口不支持 `response_format.type=json_schema`。因此 Phase 0 明确记录服务端 strict JSON Schema 为不支持，不再把它作为该 endpoint 的失败条件；业务边界仍必须通过本地 Pydantic 校验，非法或多余字段会被拒绝。

探针使用现有 `pipelines/report/configs/report.yaml`，只从配置指定的环境变量读取密钥，不打印或保存密钥：

```bash
python -m inspection_agent.phase0.check_llm_capabilities
```

当前状态：**需要重新执行在线验证**。之前的调用已经通过第一项原生 Tool Calling，但在服务端不支持的 `json_schema` 格式处返回 HTTP 400。探针现已改为 `json_object + 本地 Pydantic`；重新执行后还需确认 JSON 输出和连续 Tool Calling。Phase 7 仍只能在探针全部完成后把该 endpoint 标记为可用。

## 测试命令

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/pytest tests/unit tests/integration/test_phase0_mcp.py
```

执行结果：

```text
10 passed in 2.05s
```

依赖导入检查已通过：`mcp / pydantic / pytest / openai / yaml`。`.venv/` 已确认命中仓库 `.gitignore`。本环境没有安装 CUDA、Ultralytics、PyTorch、YOLO 或 SAM 等视觉重型依赖。

## 参考依据

- MCP Python SDK v2 文档：https://py.sdk.modelcontextprotocol.io/
- MCP Python SDK PyPI：https://pypi.org/project/mcp/
- Pydantic PyPI：https://pypi.org/project/pydantic/
- pytest PyPI：https://pypi.org/project/pytest/
- OpenAI Python SDK PyPI：https://pypi.org/project/openai/
