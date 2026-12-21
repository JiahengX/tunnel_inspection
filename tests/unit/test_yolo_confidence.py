import csv
import json

import numpy as np
import pytest

pytest.importorskip("ultralytics")
from yolo_detector.scripts import analyze_confidence as ac
from yolo_detector.yolo import confidence as cf


def record(path, second=False):
    return dict(image=str(path), shape=[960, 960], original=[96, 96], pad=[0, 0],
                gt_classes=[0, 0, 0, 0, 1], gt_sizes=[20]*5,
                gt_boxes=[[100*i, 0, 100*i+20, 20] for i in range(5)],
                scores=[.95, .8, .75, .4, .005, .25], classes=[2, 0, 0, 0, 0, 1],
                boxes=[[100*i, 0, 100*i+20, 20] for i in range(6)],
                iou=[[.95, .85, .7, 0, 0, 0], [0, 0, 0, 0 if second else .7, .9, 0],
                     [0, 0, 0, .8 if second else 0, 0, 0], [0, 0, 0, 0, 0, .3], [0, 0, 0, 0, 0, .5]])


def detection(second=False):
    return ac.sweep.ImageDetections.from_record(record("a.jpg", second), .5)


def test_align_reordered_and_reject_wrong_gt():
    one, two = record("one"), record("two")
    rev = {**one, **{k: one[k][::-1] for k in ("gt_classes", "gt_sizes", "gt_boxes", "iou")}}
    rows = list(cf.aligned([[one, two], [two, rev]]))
    assert rows[0][1] == rows[0][2] == one
    with pytest.raises(ValueError, match="Unmatched GT"):
        list(cf.aligned([[one], [dict(one, gt_classes=[2]*5)]]))
    with pytest.raises(ValueError, match="Duplicate"):
        list(cf.aligned([[one, one], [one]]))


def test_matching_duplicates_and_oracle():
    images = {"a": (detection(), detection(True))}
    rows, exclusive = cf.complement(images, .15)
    small = next(r for r in rows if r["size"] == "small" and r["label"] == "Crack")
    assert [small[k] for k in ("both", "r2_only", "self_only", "neither")] == [1]*4
    assert small["oracle_union_recall"] == .75
    assert {r["gt_id"] for r in exclusive} == {1, 2}
    assert len(cf.complement(images, .005)[1]) == 2
    assert len(cf.complement(images, .003)[1]) == 1
    gt, preds = cf.details(detection(True), record("a", True), {})
    assert gt[0]["max_iou_class"] == "Water stain" and gt[0]["best_same_conf"] == pytest.approx(.8)
    assert gt[1]["status_015"] == "low_confidence"
    assert gt[3]["status_015"] == "localization"
    fixed = [r for r in preds if r["threshold"] == .15]
    assert fixed[0]["error"] == "wrong_class" and fixed[2]["error"] == "duplicate"
    assert sum(r["outcome"] == "TP" for r in fixed) == 3


def test_global_and_per_class_topk():
    im = detection()
    n, hits, pairs = cf.topk(im, 1, False)
    assert n == 1 and hits.sum() == 1 and not pairs
    n, hits, pairs = cf.topk(im, 1, True)
    assert n == 3 and hits.sum() == 2 and pairs == {0: 1, 4: 5}
    im.iou[1, 0] = .9
    assert cf.topk(im, 1, False)[1].sum() == 2


def test_class_budgets_ties_and_joint_thresholds():
    a = record("a")
    a["scores"][3] = .75  # true positive tied with duplicate
    images = [ac.sweep.ImageDetections.from_record(a, .5), detection(True)]
    curves = cf.class_curves(images)
    crack = curves["Crack"]
    for budget in (0, .5, 1., 3.):
        best = cf.optimum(crack, budget)
        choices = []
        for cut in sorted({1., .001, *(float(s) for im in images for s in im.scores)}):
            r = ac.operating(images, cut)[0][0]
            if r["fppi"] <= budget:
                choices.append((r["tp"], -r["fp"]))
        assert (best["tp"], -best["fp"]) == max(choices)
    assert cf.optimum(crack, 0)["fp"] == 0
    chosen = [cf.optimum(rows) for rows in curves.values()]
    joint = cf.joint_metrics(images, [r["threshold"] for r in chosen])
    for r, expected in zip(joint, chosen):
        assert (r["tp"], r["fp"]) == (expected["tp"], expected["fp"])
    assert joint[3]["tp"] == sum(r["tp"] for r in chosen)


def test_distribution_and_empty_gt():
    rows = [dict(confidence=x, max_iou=y) for x, y in ((.1, .9), (.1, .9), (.3, .8), (.6, .7))]
    assert cf.distribution(rows)["spearman"] == pytest.approx(-1.)
    assert cf.distribution(rows[:1])["pearson"] is None
    r = dict(record("empty"), gt_classes=[], gt_boxes=[], gt_sizes=[], iou=[])
    im = ac.sweep.ImageDetections.from_record(r, .5)
    gt, preds = cf.details(im, r, {})
    assert not gt and all(p["error"] == "background" for p in preds)
    assert cf.class_curves([im])["Crack"][0]["recall"] is None


@pytest.mark.parametrize("dual", [False, True])
def test_cached_cli(tmp_path, monkeypatch, dual):
    from yolo_detector.dataset_config import write_data_yaml

    folder = tmp_path / "images/val"
    folder.mkdir(parents=True)
    for name in ("H8_50", "other"):
        ac.cv2.imwrite(str(folder / f"{name}.jpg"), np.zeros((96, 96, 3), np.uint8))
    write_data_yaml(tmp_path)
    data = tmp_path / "data.yaml"
    paths, _ = ac.sweep._dataset_split(data, "val")
    base = ac.res.cache_settings(data, paths)
    native = dict(ac.res.NATIVE, imgsz=960, batch=1, device="cpu")

    def checkpoint(args, name, seed):
        model = tmp_path / (name + ".pt")
        return dict(path=str(model), sha256=ac.sweep.sha256(model))

    monkeypatch.setattr(ac.res, "checkpoint", checkpoint)
    models = (*cf.MODELS, ac.DUAL_R2) if dual else cf.MODELS
    for i, model in enumerate(models):
        path = tmp_path / (ac.res.MODELS[model] + ".pt")
        path.write_bytes(model.encode())
        key = ac.sweep.fingerprint(dict(base, model_sha256=ac.sweep.sha256(path), model=model, native_args=native))
        ac.sweep.write_cache(tmp_path / (key + ".json.gz"), [record(p, bool(i)) for p in paths])
    out = ac.main(["--data", str(data), "--cache-dir", str(tmp_path), "--device", "cpu",
                   "--output", str(tmp_path / "reports")] + (["--include-dual"] if dual else []))
    settings = json.loads((out / "settings.json").read_text())
    assert all(r["reused"] for r in settings["checkpoints"].values())
    result = json.loads((out / "summary.json").read_text())
    assert len(result["thresholds"]) == 3 * len(models)
    if dual:
        row = next(r for r in result["three_way"] if r["subset"] == "val" and r["label"] == "Crack"
                   and r["size"] == "small" and r["threshold"] == .15)
        assert row["all_three"] == row["r2_only"] == row["self_dual"] == row["none"] == 2
        assert row["oracle_union_recall"] == .75
        with (out / "three_way_gt.csv").open() as f:
            patterns = {r["pattern"] for r in csv.DictReader(f) if r["threshold"] == "0.15"}
        assert patterns == {"YYY", "NNN", "NYY", "YNN"}
    else:
        assert "three_way" not in result
    assert set(r["subset"] for r in result["joint"]) == set(ac.SUBSETS)
    with (out / "gt.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 10 * len(models)
    assert (out / "summary.md").exists() and list(out.glob("exclusive_*.jpg"))
    assert len(list(out.glob("pr_fppi_*.png"))) == 3
