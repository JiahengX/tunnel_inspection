from pipelines.report.pipeline.report_pipeline import ReportPipeline


class FakeClient:
    def __init__(self) -> None:
        self.calls = []

    def generate(self, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        return "# generated"


def _pipeline(tmp_path) -> ReportPipeline:
    pipeline = ReportPipeline.__new__(ReportPipeline)
    pipeline.client = FakeClient()
    pipeline.output_dir = tmp_path
    return pipeline


def test_legacy_detection_json_entry_remains_compatible(tmp_path) -> None:
    pipeline = _pipeline(tmp_path)
    detection = {
        "image_id": "image-1",
        "image_shape": [100, 200],
        "segments": [],
    }

    generated = pipeline.generate(detection)
    saved = pipeline.generate_and_save(detection)

    assert generated == "# generated"
    assert saved == tmp_path / "image-1_report.md"
    assert saved.read_text(encoding="utf-8") == "# generated\n"
    assert len(pipeline.client.calls) == 2


def test_legacy_report_prompt_omits_model_scores(tmp_path) -> None:
    pipeline = _pipeline(tmp_path)
    detection = {
        "image_id": "image-1",
        "image_shape": [100, 200],
        "segments": [
            {
                "class_name": "Crack",
                "confidence": 0.02,
                "sam_predicted_iou": 0.1,
                "box_xyxy": [1, 2, 3, 4],
            }
        ],
    }

    pipeline.generate(detection)

    prompt = pipeline.client.calls[0][1]
    assert '"confidence"' not in prompt
    assert '"sam_quality"' not in prompt


def test_agent_report_entry_uses_formal_report_prompt(tmp_path) -> None:
    pipeline = _pipeline(tmp_path)

    generated = pipeline.generate_agent_report({"analysis_status": "not_completed"})

    assert generated == "# generated"
    prompt = pipeline.client.calls[0][1]
    assert "# 隧道巡检与运维报告" in prompt
    assert "## 7. 维修工单内容" in prompt
    assert "不得声称已经创建" in prompt
