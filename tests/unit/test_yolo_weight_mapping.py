from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

from yolo_detector.yolo.trainer import ROOT, YOLOTrainer, _sha256, load_yaml
from yolo_detector.yolo import weight_mapping
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.yolo.sfs import ResidualSnakeSFS, SnakeSFS
from yolo_detector.yolo.weight_mapping import DETECT_BRANCHES, map_pretrained_weights


MAPPED_CONFIG = ROOT / "yolo_detector/configs/experiments/p2_mapped.yaml"


@pytest.fixture(scope="module")
def official_weights() -> Path:
    pytest.importorskip("ultralytics")
    override = os.environ.get("YOLO26N_TEST_WEIGHTS")
    path = Path(override) if override else ROOT / "checkpoints/weights/yolo26n.pt"
    if not path.is_file() and override is None:
        pytest.skip("Set YOLO26N_TEST_WEIGHTS or provide checkpoints/weights/yolo26n.pt")
    assert _sha256(path) == load_yaml(MAPPED_CONFIG)["weight_mapping"]["source_sha256"]
    return path.resolve()


def test_mapped_run_preserves_p2_experiment_settings():
    original = load_yaml(MAPPED_CONFIG.with_name("p2.yaml"))
    mapped = load_yaml(MAPPED_CONFIG)
    for key in ("schema_version", "model", "data", "project", "train"):
        assert mapped[key] == original[key]
    assert mapped["name"] == "p2_mapped"
    assert mapped["exist_ok"] is False


def test_p2_experiment_names_match_weight_mapping():
    for path in MAPPED_CONFIG.parent.glob("p2*.yaml"):
        config = load_yaml(path)
        assert config["name"] == config["experiment"] == path.stem
        assert bool(config.get("weight_mapping")) == path.stem.startswith("p2_mapped")
        assert (ROOT / config["model"]).is_file()


def test_official_weights_match_and_p2_forward(official_weights):
    from ultralytics import YOLO

    config = load_yaml(MAPPED_CONFIG)
    source = YOLO(str(official_weights)).model.eval()
    target = YOLO(str(ROOT / config["model"])).model.eval()
    before = {key: value.clone() for key, value in target.state_dict().items()}
    report = map_pretrained_weights(source, target, config["weight_mapping"])
    source_state, target_state = source.state_dict(), target.state_dict()

    layer_pairs = {**{i: i for i in range(17)}, 17: 23, 19: 25, 20: 26, 22: 28}
    expected = {}
    for src, dst in layer_pairs.items():
        for suffix, value in source.model[src].state_dict().items():
            key = f"model.{dst}.{suffix}"
            if key in before and before[key].shape == value.shape:
                expected[key] = f"model.{src}.{suffix}"
    for family in DETECT_BRANCHES:
        for src_index in range(3):
            src_prefix = f"model.23.{family}.{src_index}"
            dst_prefix = f"model.29.{family}.{src_index + 1}"
            if family.endswith("cv2"):
                suffixes = getattr(source.model[23], family)[src_index].state_dict()
            else:
                # The first depthwise convolution retains its input width at each stride.
                suffixes = (f"0.0.{key}" for key in getattr(source.model[23], family)[src_index][0][0].state_dict())
            for suffix in suffixes:
                expected[f"{dst_prefix}.{suffix}"] = f"{src_prefix}.{suffix}"

    reported = {entry["target"]: entry["source"] for group in report["mappings"] for entry in group["transferred"]}
    assert reported == expected
    assert report["summary"]["transferred_tensors"] == len(expected)
    assert report["summary"]["skipped_target_tensors"] == len(before) - len(expected)
    for key, value in target_state.items():
        expected_value = source_state[expected[key]] if key in expected else before[key]
        assert torch.equal(value, expected_value), key
    for family in ("cv3", "one2one_cv3"):
        for branch in getattr(target.model[-1], family):
            assert branch[0][1].conv.out_channels == 32

    with torch.inference_mode():
        predictions, raw = target(torch.zeros(1, 3, 64, 64))
    assert predictions.ndim == 3 and predictions.shape[0] == 1
    if target.model[-1].end2end:
        assert predictions.shape[-1] == 6
    else:
        assert predictions.shape == (1, 7, 340)
    assert torch.isfinite(predictions).all()
    for branch in ("one2many", "one2one"):
        assert raw[branch]["boxes"].shape == (1, 4, 340)
        assert raw[branch]["scores"].shape == (1, 3, 340)
        assert torch.isfinite(raw[branch]["boxes"]).all()
        assert torch.isfinite(raw[branch]["scores"]).all()


def test_baseline_lfp_compares_with_native_loading(official_weights):
    from ultralytics.cfg import get_cfg
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import load_checkpoint

    config = load_yaml(MAPPED_CONFIG.with_name("baseline_lfp.yaml"))
    source, _ = load_checkpoint(str(official_weights))
    trainer = DetectionTrainer.__new__(DetectionTrainer)
    trainer.args = get_cfg()
    trainer.data = {"nc": 3, "channels": 3, "names": {0: "Crack", 1: "Spalling", 2: "Water stain"}}
    baseline = trainer.get_model(cfg=source.yaml, weights=source, verbose=False)
    target = load_yolo(ROOT / config["model"]).model
    before = {key: value.clone() for key, value in target.state_dict().items()}
    report = map_pretrained_weights(source, target, config["weight_mapping"])
    source_state, baseline_state = source.state_dict(), baseline.state_dict()
    target_state = target.state_dict()
    copied = {}
    for group in report["mappings"]:
        for entry in group["transferred"]:
            source_key, target_key = entry["source"], entry["target"]
            _, index, suffix = source_key.split(".", 2)
            expected_index = int(index) if int(index) <= 10 else int(index) + 3
            assert target_key == f"model.{expected_index}.{suffix}"
            assert source_state[source_key].shape == target_state[target_key].shape
            assert torch.equal(target_state[target_key], source_state[source_key]), target_key
            assert torch.equal(target_state[target_key], baseline_state[source_key]), source_key
            copied[source_key] = target_key
    copied_targets = set(copied.values())
    for key in target_state.keys() - copied_targets:
        assert torch.equal(target_state[key], before[key]), key

    native_only = {
        key for key in baseline_state.keys() - copied.keys()
        if key in source_state and torch.equal(baseline_state[key], source_state[key])
    }
    assert len(copied) == 588
    native_width = baseline.model[-1].cv3[0][0][1].conv.out_channels
    if native_width == 64:
        assert len(native_only) == 18
        assert all(key.endswith(".num_batches_tracked") for key in native_only)
    else:
        # Newer Ultralytics releases can retain the source's 80-channel classification width.
        assert native_width == 80 and len(native_only) == 108
    assert all(key.startswith(("model.23.cv3.", "model.23.one2one_cv3.")) for key in native_only)


@pytest.mark.parametrize(
    "experiment,lfp_count,expected_target,expected_transfer",
    [
        ("p2_mapped", 0, 902, 588), ("p2_mapped_lfp", 4, 910, 588), ("baseline_lfp", 3, 714, 588),
        ("p2_mapped_lfp_crack_pos_w2", 4, 910, 588),
        ("p2_mapped_lfp_3scale", 3, 908, 588),
        ("p2_mapped_snake_sfs", 0, 993, 586),
        ("p2_mapped_snake_sfs_p2_only", 0, 932, 588),
        ("p2_mapped_snake_sfs_p2_only_residual", 0, 934, 588),
        ("p2_mapped_lfp_snake_sfs_p2_only_residual", 4, 942, 588),
        ("p2_mapped_lfp_dynamic_mixed_sfs_p2_only_residual", 4, 946, 588),
        ("p2_mapped_lfp_dynamic_mixed_sfs_6s2p_p2_only_residual", 4, 946, 588),
        ("p2_mapped_lfp_dynamic_mixed_sfs_6s2p_branch_aware_p2_only_residual", 4, 964, 588),
        ("r2_snake100_spiral025", 4, 964, 588),
        ("r2_snake050_spiral025", 4, 964, 588),
        ("r2_p2_self_sampling", 4, 964, 588),
        ("r2_dual_source_sampling", 4, 964, 588),
    ],
)
def test_training_initialization_keeps_mapped_weights(
    official_weights, tmp_path, monkeypatch, experiment, lfp_count, expected_target, expected_transfer
):
    from ultralytics.engine import model as engine_model
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import load_checkpoint

    fixed_r2 = experiment.startswith("r2_")
    residual = fixed_r2 or experiment.endswith("_residual")
    mixed = fixed_r2 or "_dynamic_mixed_" in experiment
    branch_aware = fixed_r2 or "_branch_aware_" in experiment

    class InitializationChecked(Exception):
        pass

    config = load_yaml(MAPPED_CONFIG.with_name(f"{experiment}.yaml"))
    dataset_file = tmp_path / "dataset.yaml"
    names = {0: "Crack", 1: "Spalling", 2: "Water stain"}
    dataset_file.write_text(yaml.safe_dump({"names": names}), encoding="utf-8")
    config.update(data=str(dataset_file), project=str(tmp_path / "runs"))
    config["train"]["pretrained"] = str(official_weights)
    config_file = tmp_path / f"{experiment}.yaml"
    config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
    source, _ = load_checkpoint(str(official_weights))
    source_state = source.state_dict()
    initialized_lfp, initialized_sfs = {}, {}
    apply_mapping = weight_mapping.map_pretrained_weights

    def capture_initial_lfp(source, model, mapping):
        for index in range(11, 11 + lfp_count):
            for key, value in model.model[index].state_dict().items():
                initialized_lfp[f"model.{index}.{key}"] = value.clone()
        for index, module in enumerate(model.model):
            if isinstance(module, (SnakeSFS, ResidualSnakeSFS)):
                for key, value in module.state_dict().items():
                    initialized_sfs[f"model.{index}.{key}"] = value.clone()
        return apply_mapping(source, model, mapping)

    def check_training_model(self):
        self.setup_model()
        self.set_model_attributes()
        assert self.args.pretrained is False
        state = self.model.state_dict()
        report = self.weight_mapping_report
        for group in report["mappings"]:
            for entry in group["transferred"]:
                assert torch.equal(state[entry["target"]], source_state[entry["source"]]), entry["target"]
        initialized_new = {**initialized_lfp, **initialized_sfs}
        for key, initialized in initialized_new.items():
            assert torch.equal(state[key], initialized), key
        assert len(initialized_lfp) == 2 * lfp_count
        assert report["summary"]["transferred_tensors"] == expected_transfer
        assert report["summary"]["target_tensors"] == expected_target
        assert {entry["target"] for entry in report["unmapped_target"]} >= initialized_new.keys()
        if fixed_r2 or "_sfs" in experiment:
            p2_only = fixed_r2 or "_p2_only" in experiment
            expected_sfs = 30 if p2_only else 91
            if residual:
                expected_sfs += 2  # projection weight and scalar alpha
            if mixed:
                expected_sfs += 4  # Spiral grid, shared offsets, router weight and bias
            if branch_aware:
                expected_sfs += 18  # three bias-free Conv + BN blocks
            assert len(initialized_sfs) == expected_sfs
            neck_mismatches = {
                entry["source"] for group in report["mappings"] for entry in group["skipped"]
                if entry["source"].startswith(("model.13.", "model.16."))
            }
            assert neck_mismatches == (set() if p2_only else {"model.13.cv1.conv.weight", "model.16.cv1.conv.weight"})
            if p2_only:
                for index in (13, 16):
                    target_index = index + lfp_count
                    assert torch.equal(
                        state[f"model.{target_index}.cv1.conv.weight"],
                        source_state[f"model.{index}.cv1.conv.weight"],
                    )
        self.run_callbacks("on_train_start")
        if residual:
            layer, = [module for module in self.model.model if isinstance(module, ResidualSnakeSFS)]
            assert layer.alpha.item() == 0
            if fixed_r2:
                expected_scales = load_yaml(ROOT / config["model"])["head"][12][3][-2:]
                assert [layer.snake_sfs.snake_scale, layer.snake_sfs.spiral_scale] == expected_scales
            for self.epoch, value in enumerate((0.125, -0.25)):
                if mixed:
                    self.run_callbacks("on_train_epoch_start")
                    router = layer.snake_sfs.router
                    router.train()
                    if branch_aware:
                        router(torch.zeros(1, 48, 3, 5), torch.zeros(1, 16, 3, 5))
                    else:
                        router(torch.zeros(1, router.in_channels, 3, 5))
                with torch.no_grad():
                    layer.alpha.fill_(value)
                self.run_callbacks("on_train_epoch_end")
        raise InitializationChecked

    monkeypatch.setattr(engine_model.checks, "check_pip_update_available", lambda: None)
    monkeypatch.setattr(DetectionTrainer, "get_dataset", lambda self: {"nc": 3, "channels": 3, "names": names})
    monkeypatch.setattr(DetectionTrainer, "train", check_training_model)
    monkeypatch.setattr(weight_mapping, "map_pretrained_weights", capture_initial_lfp)
    wrapper = YOLOTrainer(config_file)
    with pytest.raises(InitializationChecked):
        wrapper.train(device="cpu")

    run_dir = wrapper.model.trainer.save_dir
    stats = run_dir / "residual_stats.csv"
    router_csv = run_dir / "router_stats.csv"
    if mixed:
        with router_csv.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["epoch"] for row in rows] == ["1", "2"]
        assert all(float(row["snake_mean"]) == 0.5 for row in rows)
    else:
        assert not router_csv.exists()
    if residual:
        with stats.open(newline="", encoding="utf-8") as stream:
            assert list(csv.DictReader(stream)) == [
                {"epoch": "1", "alpha": "0.125"}, {"epoch": "2", "alpha": "-0.25"},
            ]
    else:
        assert not stats.exists()
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["seed"] == 0
    if experiment in {"baseline_lfp", "p2_mapped_lfp_3scale"} or "_snake_sfs" in experiment:
        resolved = load_yaml(run_dir / "experiment.resolved.yaml")
        assert resolved["ultralytics_args"]["deterministic"] is True
    report = json.loads((run_dir / metadata["weight_mapping_report"]).read_text(encoding="utf-8"))
    expected_pretrained = {"path": str(official_weights), "sha256": config["weight_mapping"]["source_sha256"]}
    assert report["pretrained_weights"] == metadata["pretrained_weights"] == expected_pretrained
    assert report["summary"]["transferred_tensors"] > 0
