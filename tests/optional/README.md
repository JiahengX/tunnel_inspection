# Optional Phase 8 tests

默认测试不会访问在线 LLM，也不会加载 YOLO、SAM 或 CUDA 依赖。

在线 endpoint smoke test：

```bash
RUN_ONLINE_LLM_SMOKE=1 .venv/bin/pytest -m online_llm tests/optional/test_online_llm_smoke.py
```

真实视觉 Pipeline smoke test（需要现有权重和可用配置设备）：

```bash
RUN_REAL_VISION_TESTS=1 .venv/bin/pytest -m real_vision tests/optional/test_real_vision.py
```
