import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")
from ultralytics.cfg import DEFAULT_CFG_DICT
from ultralytics.utils.loss import E2ELoss

from yolo_detector.dataset_config import CLASS_NAMES, write_data_yaml
from yolo_detector.scripts import diagnose_assigner as da, eval_resolution as res
from yolo_detector.scripts.final_experiments import R2, R2_W2, config
from yolo_detector.yolo.crack_ablation import CELLS, COMPARISON_MODELS, MAIN_CHAIN, LFP_W2, contrasts, crack_operating_points
from yolo_detector.yolo.crack_loss import CrackDetectionLoss, criterion_for
from yolo_detector.yolo.trainer import YOLOTrainer

NAME = "p2_mapped_crack_pos_w2"


@pytest.fixture(params=[NAME, R2_W2, LFP_W2])
def model(request):
    model = da.load_yolo(config(request.param)["model"]).model.float().eval()
    model.args = SimpleNamespace(**DEFAULT_CFG_DICT)
    model.names = dict(enumerate(CLASS_NAMES))
    return model


def test_config_and_background():
    assert config(NAME) == dict(config("p2_mapped"), name=NAME, experiment=NAME, crack_pos_weight=2.)
    assert res.MODELS[NAME] == NAME
    image = res.sweep.ImageDetections.from_record(dict(gt_classes=[0], gt_sizes=[10],
        scores=[.8, .7, .6, .5, .4], classes=[0, 0, 1, 0, 0], iou=[[1, .8, .9, .3, .05]]), .5)
    row, _ = res.metrics([image], .15, ap=False)
    assert (row["small_crack_tp"], row["crack_fp_count"], row["crack_background_fp"]) == (1, 3, 1)


def inputs(model, labels):
    with torch.no_grad():
        raw = model(torch.randn(1, 3, 96, 96))[1]
    batch = dict(batch_idx=torch.zeros(len(labels)), cls=torch.tensor(labels).float(),
                 bboxes=torch.tensor([[.3, .4, .3, .3], [.75, .6, .35, .4]])[:len(labels)])
    for branch in da.BRANCHES:
        pred = raw[branch]
        pred["scores"] = torch.randn_like(pred["scores"], requires_grad=True)
        pred["boxes"] = torch.full_like(pred["boxes"], 2., requires_grad=True)
    return raw, batch


@pytest.mark.parametrize("labels", [[0, 2], [1], []])
def test_native_and_weighted_gradients(model, labels):
    raw, batch = inputs(model, labels)
    native, identity, weighted = E2ELoss(model), E2ELoss(model, loss_fn=CrackDetectionLoss), criterion_for(model, 2.)
    for loss in (native, identity, weighted):
        for _ in range(17):
            loss.update()
        assert (loss.updates, loss.o2m, loss.o2o) == (native.updates, native.o2m, native.o2o)
    tensors = [raw[b][key] for b in da.BRANCHES for key in ("scores", "boxes")]
    def run(criterion):
        value, log = criterion(raw, batch)
        grads = torch.autograd.grad(value.sum(), tensors, allow_unused=True)
        return value, log, grads
    original, original_log, reference = run(native)
    same, same_log, unchanged = run(identity)
    assert torch.equal(same, original) and torch.equal(same_log, original_log)
    for before, after in zip(reference, unchanged):
        assert (after is None if before is None else torch.equal(after, before))
    actual, log, grads = run(weighted)
    assert torch.equal(actual[[0, 2]], original[[0, 2]])
    assert torch.equal(log[[0, 2]], original_log[[0, 2]])
    if 0 not in labels:
        assert torch.equal(actual, original)
    for j, branch in enumerate(da.BRANCHES):
        b = getattr(weighted, branch)
        pred = raw[branch]
        observed = da.probe(b, pred, batch)
        assigned, _, targets, fg, _ = observed["output"]
        mask = fg.bool() & (assigned == 0)
        if 0 in labels:
            assert mask.any()
        elements = b.bce(pred["scores"].transpose(1, 2), targets)
        expected = elements.clone()
        expected[..., 0][mask] *= 2
        branch_loss = b.loss(pred, batch)[0]
        torch.testing.assert_close(branch_loss[1], expected.sum()/targets.sum().clamp_min(1)*model.args.cls)
        expected_grad = reference[j*2].clone()
        expected_grad[:, 0][mask] *= 2
        assert torch.equal(grads[j*2], expected_grad)
        box = reference[j*2+1]
        assert (grads[j*2+1] is None if box is None else torch.equal(grads[j*2+1], box))
        assert not b.bce._forward_hooks and not b.assigner._forward_hooks
        if labels:
            from collections import defaultdict
            tables = defaultdict(list)
            gt = torch.cat((batch["cls"][:, None], observed["inputs"][4][0]), 1).numpy()
            with torch.no_grad():
                da.rows_for(observed, pred, b, {"gt": gt}, dict(imgsz=96), tables)
            for row in tables["classification"]:
                factor = 2 if row["cls"] == "Crack" and row["component"] == "assigned_class" else 1
                assert row["logit_gradient_abs_sum"] == pytest.approx(factor * row["native_logit_gradient_abs_sum"])
                assert row["bce_sum"] == pytest.approx(factor * row["native_bce_sum"])


def test_zero_soft_foreground(model, monkeypatch):
    raw, batch = inputs(model, [0, 2])
    for branch in da.BRANCHES:
        b = getattr(criterion_for(model, 2.), branch)
        pred = raw[branch]
        original = b.assigner.forward

        def controlled(*args):
            labels, boxes, targets, fg, ids = original(*args)
            labels.zero_()
            targets.zero_()
            fg.zero_()
            fg[0, :3] = True
            labels[0, 2] = 2
            targets[0, 1, 0] = .35
            targets[0, 2, 2] = .4
            return labels, boxes, targets, fg, ids

        monkeypatch.setattr(b.assigner, "forward", controlled)
        value = b.loss(pred, batch)[0][1]
        grad, = torch.autograd.grad(value, pred["scores"])
        expected = pred["scores"].detach().sigmoid()
        expected[0, 0, 1] -= .35
        expected[0, 2, 2] -= .4
        expected[0, 0, :2] *= 2
        torch.testing.assert_close(grad, expected * model.args.cls)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_amp_backward(model, device):
    model.to(device)
    criterion = criterion_for(model, 2.)
    batch = dict(batch_idx=torch.zeros(1, device=device), cls=torch.zeros(1, device=device),
                 bboxes=torch.tensor([[.5, .5, .3, .3]], device=device))
    with torch.autocast(device):
        output = model(torch.rand(1, 3, 96, 96, device=device))
        value = criterion(output, batch)[0].sum()
    value.backward()
    for b in da.BRANCHES:
        grad = getattr(model.model[-1], b)["cls_head"][0][-1].bias.grad
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("experiment", [NAME, R2_W2, LFP_W2])
def test_setup_save_resume_without_training(tmp_path, monkeypatch, experiment):
    import cv2
    import numpy as np
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.engine import model as engine_model
    from yolo_detector.scripts.final_experiments import checkpoint

    cfg = config(experiment)
    source = Path(os.getenv("YOLO26N_TEST_WEIGHTS", cfg["train"]["pretrained"]))
    if not source.is_file():
        pytest.skip("Official YOLO26n weights unavailable")
    for split in ("train", "val"):
        for folder in ("images", "labels"):
            (tmp_path / folder / split).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / f"images/{split}/sample.jpg"), np.full((96, 96, 3), 120, np.uint8))
        (tmp_path / f"labels/{split}/sample.txt").write_text("0 .5 .5 .3 .3")
    write_data_yaml(tmp_path)
    cfg.update(data=str(tmp_path / "data.yaml"), project=str(tmp_path))
    cfg["train"].update(pretrained=str(source.resolve()), device="cpu", workers=0, batch=1, plots=False)
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(engine_model.checks, "check_pip_update_available", lambda: None)
    monkeypatch.setattr("ultralytics.data.utils.check_font", lambda *_: None)
    monkeypatch.setattr(DetectionTrainer, "read_results_csv", lambda self: {})

    class SetupDone(Exception):
        pass

    def setup_only(self):
        self._setup_train()
        assert self.model.crack_pos_weight == self.ema.ema.crack_pos_weight == 2
        for branch in da.BRANCHES:
            assert getattr(self.model.criterion, branch).crack_pos_weight == 2
        if experiment == R2_W2:
            callbacks = [fn.__name__ for fn in self.callbacks["on_train_epoch_end"]]
            assert "_write_residual_stats" in callbacks and "finish_router_epoch" in callbacks
        if not self.resume:
            self.run_callbacks("on_train_start")
            assert self.weight_mapping_report["summary"]["transferred_tensors"] == 588
            self.epoch = 8
            self.fitness = self.best_fitness = .5
            with torch.no_grad():
                next(self.ema.ema.parameters()).fill_(.125)
            assert self.save_model()
        else:
            assert self.start_epoch == self.model.criterion.updates == 9
            assert self.model.criterion.o2m == self.model.criterion.decay(9)
            assert not hasattr(self, "weight_mapping_report")
            assert torch.all(next(self.model.parameters()) == .125)
        raise SetupDone

    monkeypatch.setattr(DetectionTrainer, "train", setup_only)
    with pytest.raises(SetupDone):
        YOLOTrainer(path).train()
    info = checkpoint(SimpleNamespace(runs=tmp_path), experiment, 0)
    last = Path(info["path"]).with_name("last.pt")
    loaded = da.load_yolo(last).model
    assert loaded.crack_pos_weight == 2 and loaded.criterion is None
    with pytest.raises(SetupDone):
        YOLOTrainer(path).train(resume=last)


def test_weighted_diagnostics(tmp_path, monkeypatch):
    import csv
    import sys
    import cv2
    import numpy as np

    monkeypatch.setattr("ultralytics.data.utils.check_font", lambda *_: None)
    for split, name in (("train", "train"), ("val", "H8_50"), ("val", "second")):
        for folder in ("images", "labels"):
            (tmp_path / folder / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path/f"images/{split}/{name}.jpg"), np.full((64, 96, 3), 128, np.uint8))
        (tmp_path/f"labels/{split}/{name}.txt").write_text("0 .35 .5 .2 .3\n2 .75 .5 .2 .3")
    write_data_yaml(tmp_path)
    data = str(tmp_path/"data.yaml")
    common = ["--data", data, "--output", str(tmp_path), "--device", "cpu", "--imgsz", "128"]
    argv = ["diagnose_assigner.py", *common, "--train-data", data, "--models", *COMPARISON_MODELS, "--runs", str(tmp_path)]
    for label in COMPARISON_MODELS:
        name = res.MODELS[label]
        if label == "baseline":
            from ultralytics.nn.tasks import DetectionModel
            wrapper = da.load_yolo("yolo26n.yaml")
            wrapper.model = DetectionModel(wrapper.model.yaml, nc=3, verbose=False)
        else:
            wrapper = da.load_yolo(config(name)["model"])
        wrapper.model.names = dict(enumerate(da.sweep.CLASS_NAMES))
        if name in (NAME, R2_W2, LFP_W2):
            wrapper.model.crack_pos_weight = 2.
        path = tmp_path/name/"weights/best.pt"
        path.parent.mkdir(parents=True)
        wrapper.save(path)
    monkeypatch.setattr(sys, "argv", argv)
    da.main()
    out = res.main([*common, "--models", *COMPARISON_MODELS, "--runs", str(tmp_path), "--threshold", "0.001"])
    with (out/"summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 21 and all("crack_background_fp" in r for r in rows)
    with next(tmp_path.glob("probe-*/classification.csv")).open() as f:
        assert {r["crack_pos_weight"] for r in csv.DictReader(f)} == {"1.0", "2.0"}
    with next(tmp_path.glob("probe-*/gt.csv")).open() as f:
        baseline = [r for r in csv.DictReader(f) if r["model"] == "baseline"]
    assert baseline
    for row in baseline:
        for field in ("candidates", "positives"):
            assert row["P2_" + field] == ""
            assert sum(int(row[f"P{i}_{field}"]) for i in (3, 4, 5)) == int(row[field])
    with (out/"main_ablation.csv").open() as f:
        chain = list(csv.DictReader(f))
    assert tuple(r["model"] for r in chain[:5]) == MAIN_CHAIN
    assert {r["subset"] for r in chain} == {"val", "without_H8_50", "only_H8_50"}
    assert {.01, .03, .05, .10, .15} <= {float(r["conf"]) for r in chain}
    added = {"micro_precision", "micro_recall", "macro_precision", "macro_recall", "tp_count",
             "total_fp_count", "fn_count", "small_crack_any_coverage_0.5", "small_crack_covered_count"}
    added.update(f"{cls}_{metric}" for cls in res.sweep.CLASS_PREFIXES for metric in ("f1", "f2"))
    for metric in added | {"small_crack_gt"}:
        assert metric in chain[0] and chain[0]["delta_" + metric] == ""
    assert chain[0]["delta_micro_f2"] == ""
    assert float(chain[1]["delta_small_crack_tp"]) == float(chain[1]["small_crack_tp"]) - float(chain[0]["small_crack_tp"])
    assert any(k.startswith("recall_fppi_") for k in chain[0])
    assert any(k.startswith("small_crack_recall_crack_fppi_") for k in chain[0])
    with (out/"interactions.csv").open() as f:
        interactions = list(csv.DictReader(f))
    directions = {r["metric"]: r["direction"] for r in interactions if r["source"] == "sweep"}
    assert "small_crack_gt" not in directions
    for metric in added:
        assert directions[metric] == ("lower" if metric in {"total_fp_count", "fn_count"} else "higher")
    assert {r["source"] for r in interactions} == {"sweep", "budgets", "crack_budgets"}
    assert {r["subset"] for r in interactions} == {"val", "without_H8_50", "only_H8_50"}
    assert next(tmp_path.glob("probe-*/interactions.csv")).stat().st_size
    from yolo_detector.scripts.final_experiments import inspect_checkpoint
    wrong = da.load_yolo(tmp_path/"p2_mapped/weights/best.pt")
    wrong.ckpt["train_args"] = {"imgsz": 1536}
    with pytest.raises(ValueError, match="resolution"):
        inspect_checkpoint(tmp_path/"best.pt", "p2_mapped", 0, config("p2_mapped"), wrong)
    five = res.main([*common, "--models", *MAIN_CHAIN, "--runs", str(tmp_path), "--threshold", "0.001"])
    assert (five/"main_ablation.csv").read_bytes() == (out/"main_ablation.csv").read_bytes()
    # A valid plain R2 checkpoint cannot stand in for weighted R2, nor can a weighted P2.
    from shutil import copyfile
    for other, error in ((R2, "Crack loss"), (NAME, "Layer count")):
        copyfile(tmp_path/other/"weights/best.pt", tmp_path/R2_W2/"weights/best.pt")
        with pytest.raises(ValueError, match=error):
            res.checkpoint(SimpleNamespace(runs=tmp_path), R2_W2, 0)


    for other, error in (("p2_mapped_lfp", "Crack loss"), (NAME, "Layer count")):
        copyfile(tmp_path/other/"weights/best.pt", tmp_path/LFP_W2/"weights/best.pt")
        with pytest.raises(ValueError, match=error):
            res.checkpoint(SimpleNamespace(runs=tmp_path), LFP_W2, 0)


@pytest.mark.parametrize("base,experiment", [(R2, R2_W2), ("p2_mapped_lfp", LFP_W2)])
def test_only_weight_changes(base, experiment):
    assert config(experiment) == dict(config(base), name=experiment, experiment=experiment, crack_pos_weight=2.)
    original, weighted = [da.load_yolo(config(n)["model"]).model for n in (base, experiment)]
    assert sum(p.numel() for p in original.parameters()) == sum(p.numel() for p in weighted.parameters())
    assert original.state_dict().keys() == weighted.state_dict().keys()
    assert weighted.stride.tolist() == [4, 8, 16, 32]


def test_crack_cost_and_direction():
    # A high-scoring Water FP costs no Crack budget. The tied TP and FP cannot be split.
    image = res.sweep.ImageDetections.from_record(dict(gt_classes=[0, 0], gt_sizes=[31, 32],
        scores=[.99, .9, .8, .8], classes=[2, 0, 0, 0], iou=[[0, 0, .9, 0], [0, .9, 0, 0]]), .5)
    no, one, half = crack_operating_points([image, image], .001,
        [("crack_fp", 0), ("crack_fp", 1), ("crack_fppi", 1)])
    for row in (no, one):
        assert row["crack_recall"] == .5 and row["small_crack_recall"] == 0 and row["crack_fp"] == 0
    assert half["crack_recall"] == half["small_crack_recall"] == 1 and half["crack_fp"] == 2
    rows = [dict(model=m, cost=c, subset="val") for m, c in zip(CELLS, [4, 3, 8, 5])]
    effect, = contrasts(rows[::-1], ("subset",), {"cost": "lower"})
    assert effect["interaction"] == -2 and effect["direction"] == "lower"


def test_main_ablation_signed_steps():
    from yolo_detector.yolo.crack_ablation import main_ablation, sweep_metrics

    rows = [dict(dict.fromkeys(sweep_metrics()), model=model, imgsz=960, subset="val",
                 conf=.03, small_crack_tp=tp, crack_fp_count=fp)
            for model, tp, fp in zip(MAIN_CHAIN, [3, 4, 7, 5, 6], [1, 2, 8, 3, 4])]
    result = list(main_ablation(dict(sweep=rows[::-1], budgets=[], crack_budgets=[])))
    assert [r["delta_small_crack_tp"] for r in result] == [None, 1, 3, -2, 1]
    assert result[3]["delta_crack_fp_count"] == -5
    assert result[3]["delta_small_crack_recall"] is None
