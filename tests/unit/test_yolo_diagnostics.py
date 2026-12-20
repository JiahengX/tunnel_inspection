from collections import Counter
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from yolo_detector.scripts import diagnose_model as dm
from yolo_detector.scripts.final_experiments import config
from yolo_detector.yolo.diagnostic_features import linear_cka
from yolo_detector.yolo.diagnostic_stats import class_gradients, schedule
from yolo_detector.yolo.diagnostic_regions import fractions, masks_for, queries, stratify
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
    for label in dm.sweep.CLASS_NAMES:
        for key, combined in gradients[label].items():
            cls = gradients[label + "/classification"][key]
            torch.testing.assert_close(combined, cls + gradients[label + "/regression"][key])
            torch.testing.assert_close(
                cls,
                sum(
                    gradients[label + "/" + part][key]
                    for part in ("positive", "other_foreground", "background")
                ),
            )
            if empty:
                torch.testing.assert_close(combined, gradients[label + "/background"][key])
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
        shapes = [dict(label="Crack", points=[[10, 5], [50, 5], [50, 35], [10, 35]])] if not i else []
        (tmp_path / f"images/val/{i}.json").write_text(
            json.dumps(dict(imageWidth=80, imageHeight=40, shapes=shapes))
        )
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
    assert len(tables["coordinates"]) == 2 * 3 * 3 * 8 * 5
    assert {r["zone"] for r in tables["sampling"]} == {"interior", "edge", "background"}
    assert all(r["shared_maximum"] >= r["maximum"] for r in tables["scales"])
    assert all("cka" in r and "cosine" in r for r in tables["head_correlation"])
    assert all(r["status"] == "initial_probe_only" for r in tables["schedules"])
    assert (out / "gradients.csv").exists()
    assert not list(out.rglob("*.npy"))
    assert (out / dm.R2 / "0/backbone_P2_shared.png").exists()
    assert len(tables["head_correlation"]) == 2 * 2 * 28
    assert len(tables["focus"]) == 2 * 9
    assert len(tables["router"]) == 4
    assert all(x["contribution"] == 0 for x in tables["residual"])
    assert any(r["model"] != r["reference"] for r in tables["cka"])
    assert (out / "comparison_0.jpg").exists() and (out / "report.md").exists()
    assert (out / dm.R2 / "0/L23_edge_paths.png").exists()


def test_mask_overlap_padding_and_seed(tmp_path):
    shapes = [
        dict(label=c, points=[[x, 0], [x + 9, 0], [x + 9, 19], [x, 19]])
        for c, x in (("Crack", 0), ("Crack", 5), ("Spalling", 12), ("Water stain", 24))
    ]
    (tmp_path / "val.json").write_text(json.dumps(dict(shapes=shapes, imageWidth=40, imageHeight=20)))
    frame = dict(
        path="val.jpg", valid=(0, 10, 40, 30), image=np.zeros((40, 40, 3)), seed=1, index=0, queries=3
    )
    frame["mask"] = masks_for(frame, (20, 40), tmp_path)
    assert frame["mask"][10, [1, 6, 13, 17, 24, 39]].tolist() == [1, 255, 255, 2, 3, 0]
    assert np.all(frame["mask"][:10] == 255)
    weights = fractions(frame, (10, 10))
    assert weights.sum() * 16 == pytest.approx((40 - 5 - 3) * 20)
    selected = list(queries(frame, 40, 40))
    assert selected == list(queries(frame, 40, 40))
    assert all(frame["mask"][q // 40, q % 40] != 255 for q, *_ in selected)


def test_schedule_and_history(tmp_path):
    import ultralytics

    model = dm.load_yolo(config(dm.R2)["model"])
    ckpt = dict(epoch=5, version=ultralytics.__version__, train_args=dict(epochs=11, box=6.0))
    policy = schedule(model.model, ckpt)
    assert policy["o2m"] == pytest.approx(0.45) and policy["o2o"] == pytest.approx(0.55)
    assert policy["gains"]["box"] == 6.0
    assert schedule(model.model, dict(ckpt, version="unknown"))["status"] == "initial_probe_only"
    assert schedule(model.model, dict(ckpt, epoch=-1))["reason"]
    args = dm.parse_args(["--checkpoint", "early", "epoch1.pt", "--checkpoint", "late", "epoch9.pt"])
    assert args.limit == 0 and args.models == ["early", "late"]


def test_multilabel_stratified_order(tmp_path):
    for kind in ("images", "labels"):
        (tmp_path / kind).mkdir()
    paths = []
    for i in range(12):
        paths.append(tmp_path / f"images/{i}.png")
        dm.cv2.imwrite(str(paths[-1]), np.zeros((96, 96, 3), np.uint8))
        (tmp_path / f"labels/{i}.txt").write_text(f"{i % 3} .5 .5 {(0.02, 0.06, 0.2)[i % 3]} .2")
    selected, tags = stratify(paths, 960, 42)
    assert selected == stratify(paths, 960, 42)[0] and len(set(selected)) == len(paths)
    assert len({tags[p][0] for p in selected[:3]}) == 3


def test_raw_head_similarity_and_rank():
    from collections import defaultdict
    from yolo_detector.yolo.diagnostic_features import head_stats

    tables = defaultdict(list)
    x = torch.arange(12.0).reshape(1, 3, 4)
    head_stats(torch.stack([x, -x]), np.ones((3, 4), bool), {}, tables)
    (pair,) = tables["head_correlation"]
    assert pair["cosine"] == pytest.approx(-1)
    assert pair["cka"] == pytest.approx(1)
    assert tables["head_rank"][-1]["effective_rank"] == pytest.approx(1, abs=1e-5)


def test_energy_excludes_ignored_pixels():
    from collections import defaultdict
    from yolo_detector.yolo.diagnostic_features import feature_rows

    tables = defaultdict(list)
    frame = {"mask": np.array([[0, 1, 255], [2, 3, 255]], dtype=np.uint8)}
    maps = {"stage": torch.tensor([[[[1.0, 2.0, 1000.0], [3.0, 4.0, 1000.0]]]])}
    feature_rows(frame, maps, 0, dict(model="x"), tables, None, {}, True)
    (row,) = tables["features"]
    assert [row[k] for k in ("background", "crack", "spalling", "water_stain")] == [1.0, 4.0, 9.0, 16.0]
