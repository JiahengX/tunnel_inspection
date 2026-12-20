from collections import Counter
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.scripts import diagnose_model as dm
from yolo_detector.scripts.final_experiments import config
from yolo_detector.yolo.diagnostic_features import linear_cka
from yolo_detector.yolo.diagnostic_stats import class_gradients
from yolo_detector.dataset_config import write_data_yaml


def test_error_attribution_and_small_miss():
    det = dm.sweep.ImageDetections.from_record(
        dict(
            scores=[0.9, 0.12, 0.85, 0.4],
            classes=[0, 0, 2, 0],
            gt_classes=[0, 0],
            gt_sizes=[40, 15],
            iou=[[0.9, 0, 0, 0.8], [0, 0.8, 0.95, 0]],
        ),
        0.5,
    )
    rows = list(dm.error_rows(dict(gt=np.ones((2, 5))), det, np.ones((4, 6)), 0.15))
    assert Counter(r["status"] for r in rows) == dict(TP=1, FN=1, FP=2)
    assert rows[1]["focus"] == "small_crack_fn" and rows[1]["confidence"] == pytest.approx(0.12)
    assert rows[2]["focus"] == "water_stain_fp" and rows[2]["iou"] == pytest.approx(0.95)
    assert rows[3]["focus"] == ""


def test_cka_invariance():
    x = torch.randn(32, 10)
    assert linear_cka(x, x.flip(1) * 3 + 1) == pytest.approx(1.0)
    assert linear_cka(x, torch.zeros_like(x)) is None


@pytest.mark.parametrize("empty", [False, True])
def test_gradient_decomposition_and_frozen_state(empty):
    model = dm.load_yolo(config(dm.R2)["model"]).model.eval().requires_grad_(False)
    state = {n: p.clone() for n, p in model.state_dict().items()}
    labels = torch.arange(0 if empty else 3)
    batch = dict(
        batch_idx=torch.zeros_like(labels),
        cls=labels,
        bboxes=torch.tensor([[0.2, 0.2, 0.3, 0.3], [0.5, 0.5, 0.3, 0.3], [0.8, 0.8, 0.3, 0.3]])[
            : len(labels)
        ],
    )
    gradients, counts, losses = class_gradients(model, torch.rand(1, 3, 128, 128), batch)
    assert np.isfinite(losses).all()
    if empty:
        assert losses[0] == losses[2] == 0 and not sum(counts["one2many"])
    else:
        assert all(counts["one2many"])
    for key, total in gradients["total"].items():
        parts = sum(gradients[c][key] for c in dm.sweep.CLASS_NAMES)
        torch.testing.assert_close(total, parts, atol=1e-4, rtol=1e-4)
    assert all(torch.equal(p, state[n]) for n, p in model.state_dict().items())
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


def test_hook_cleanup_and_single_head():
    model = dm.load_yolo(config(dm.R2)["model"]).model.eval()
    sampler = model.model[23].snake_sfs
    with pytest.raises(RuntimeError, match="artificial"):
        with dm.capture(model, [{}]), dm.suppress_head(sampler, 3):
            with torch.no_grad():
                masked = sampler.output_proj(torch.ones(1, 2, 64))
            raise RuntimeError("artificial")
    x = torch.ones(1, 2, 64)
    x[:, :, 24:32] = 0
    torch.testing.assert_close(sampler.output_proj(x), masked)
    assert "_route" not in vars(sampler) and "offsets_in_key_pixels" not in vars(sampler)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_batched_cli(tmp_path):
    for folder in ("images/val", "labels/val"):
        (tmp_path / folder).mkdir(parents=True)
    for i in range(2):
        dm.cv2.imwrite(str(tmp_path / f"images/val/{i}.jpg"), np.ones((40, 80, 3), np.uint8) * 120)
        (tmp_path / f"labels/val/{i}.txt").write_text("0 .5 .5 .25 .25" if i == 0 else "")
    write_data_yaml(tmp_path)
    for name in [dm.ALIASES["snake"], dm.R2]:
        wrapper = dm.load_yolo(config(name)["model"])
        wrapper.model.names = dict(enumerate(dm.sweep.CLASS_NAMES))
        path = tmp_path / name / "weights/best.pt"
        path.parent.mkdir(parents=True)
        wrapper.save(path)
    out = dm.main(
        [
            "--models",
            "snake",
            "r2",
            "--tasks",
            *dm.TASKS,
            "--runs",
            str(tmp_path),
            "--data",
            str(tmp_path / "data.yaml"),
            "--imgsz",
            "96",
            "--batch",
            "2",
            "--visual-limit",
            "1",
            "--output",
            str(tmp_path / "reports"),
        ]
    )
    tables = json.loads((out / "results.json").read_text())
    assert len(tables["coordinates"]) == 2 * 2 * 8 * 5
    assert len(tables["head_correlation"]) == 2 * 2 * 28
    assert len(tables["focus"]) == 2 * 9
    assert len(tables["router"]) == 4
    assert all(x["contribution"] == 0 for x in tables["residual"])
    assert any(r["model"] != r["reference"] for r in tables["cka"])
    assert (out / "comparison_0.jpg").exists() and (out / "report.md").exists()
    assert (out / dm.R2 / "0/L23_paths.png").exists()
