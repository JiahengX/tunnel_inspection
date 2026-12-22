"""YOLO training wrapper."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from yolo_detector.dataset_config import ORIGINAL_DATASET_DIR
from yolo_detector.sampling.weighted_sampler import install_weighted_sampler_patch
from yolo_detector.yolo.model_loader import load_yolo
from yolo_detector.yolo.router_stats import finish_router_epoch, start_router_epoch
from yolo_detector.yolo.yolo.sfs import ResidualDynamicMixedSFS, ResidualSnakeSFS


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = "yolo_detector/configs/experiments/baseline.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _serializable(value: Any) -> Any:
    """Convert training/runtime values into YAML/JSON-safe values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_serializable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _serializable(value.item())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "tolist"):
        try:
            return _serializable(value.tolist())
        except (TypeError, ValueError):
            pass
    if hasattr(value, "__dict__"):
        return _serializable(vars(value))
    return str(value)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def _runtime_versions() -> dict[str, Any]:
    import torch
    import ultralytics

    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "ultralytics": getattr(ultralytics, "__version__", "unknown"),
        "pytorch": getattr(torch, "__version__", "unknown"),
        "cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
    }


def _trainer_args(trainer: Any) -> dict[str, Any]:
    args = getattr(trainer, "args", {})
    if isinstance(args, dict):
        return _serializable(args)
    return _serializable(vars(args)) if hasattr(args, "__dict__") else {}


def _write_yaml(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as file_obj:
        yaml.safe_dump(_serializable(value), file_obj, allow_unicode=True, sort_keys=False)


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as file_obj:
        json.dump(_serializable(value), file_obj, ensure_ascii=False, indent=2)
        file_obj.write("\n")


def _write_residual_stats(trainer: Any) -> None:
    # Ultralytics rebuilds the model during setup. Read the live parameter, not the initial wrapper or EMA.
    layer = next(module for module in trainer.model.modules() if isinstance(module, ResidualSnakeSFS))
    with (Path(trainer.save_dir) / "residual_stats.csv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(("epoch", "alpha"))
        writer.writerow((trainer.epoch + 1, layer.alpha.detach().item()))


class YOLOTrainer:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG) -> None:
        self.config_path = resolve_project_path(config_path).resolve()
        self.config = load_yaml(self.config_path)
        model_path = resolve_project_path(self.config["model"]).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO model file not found: {model_path}")
        self.model_path = model_path
        print(f"Loading YOLO model: {model_path}")
        self.model = load_yolo(model_path)

    def _register_reproducibility_callbacks(
        self,
        *,
        resolved_config: dict[str, Any],
        data_path: Path,
        pretrained: dict[str, str | None] | None,
    ) -> None:
        def write_run_inputs(trainer: Any) -> None:
            save_dir = Path(trainer.save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)

            actual_args = _trainer_args(trainer)
            experiment_snapshot = deepcopy(resolved_config)
            experiment_snapshot["ultralytics_args"] = actual_args
            _write_yaml(save_dir / "experiment.resolved.yaml", experiment_snapshot)

            model_yaml = getattr(getattr(trainer, "model", None), "yaml", None)
            if model_yaml is None:
                model_yaml = getattr(getattr(self.model, "model", None), "yaml", {})
            _write_yaml(save_dir / "model.yaml", model_yaml or {"model": str(self.model_path)})
            _write_yaml(save_dir / "dataset.yaml", load_yaml(data_path))

            metadata = {
                "git_commit": _git_commit(),
                "versions": _runtime_versions(),
                "pretrained_weights": pretrained,
                "seed": actual_args.get("seed"),
                "imgsz": actual_args.get("imgsz"),
                "batch": actual_args.get("batch"),
                "epochs": actual_args.get("epochs"),
            }
            report = getattr(trainer, "weight_mapping_report", None)
            if report is not None:
                filename = "weight_mapping.json"
                _write_json(save_dir / filename, {"pretrained_weights": pretrained, **report})
                metadata["weight_mapping_report"] = filename
            _write_json(save_dir / "metadata.json", metadata)

        def write_final_metrics(trainer: Any) -> None:
            save_dir = Path(trainer.save_dir)
            _write_json(save_dir / "metrics.json", getattr(trainer, "metrics", {}) or {})

        self.model.add_callback("on_train_start", write_run_inputs)
        self.model.add_callback("on_train_end", write_final_metrics)
        self._register_sampling_callbacks()

    def _register_sampling_callbacks(self):
        layers = getattr(self.model.model, "model", ())
        if any(isinstance(layer, ResidualSnakeSFS) for layer in layers):
            self.model.add_callback("on_train_epoch_end", _write_residual_stats)
        if any(isinstance(layer, ResidualDynamicMixedSFS) for layer in layers):
            self.model.add_callback("on_train_epoch_start", start_router_epoch)
            self.model.add_callback("on_train_epoch_end", finish_router_epoch)

    def _resume_crack_run(self, checkpoint, weight, overrides):
        path = resolve_project_path(checkpoint).resolve()
        if not path.is_file() or path.name != "last.pt":
            raise ValueError("Resume requires an unfinished last.pt")
        wrapper = load_yolo(path)
        ckpt = wrapper.ckpt
        if (getattr(wrapper.model, "crack_pos_weight", None) != weight
                or ckpt.get("optimizer") is None or ckpt.get("epoch", -1) < 0
                or ckpt["epoch"] + 1 >= ckpt["train_args"]["epochs"]):
            raise ValueError("Incompatible weight or completed checkpoint")
        run = path.parent.parent
        saved = load_yaml(run / "experiment.resolved.yaml")
        if saved["experiment"] != self.config["experiment"] or saved.get("crack_pos_weight") != weight:
            raise ValueError("Resume experiment does not match checkpoint")
        if self.config["experiment"] in ("r2_crack_pos_w2", "p2_mapped_lfp_crack_pos_w2"):
            from yolo_detector.scripts.final_experiments import inspect_checkpoint
            inspect_checkpoint(path, self.config["experiment"], saved["train"].get("seed", 0),
                               self.config, wrapper)
        self._register_sampling_callbacks()
        # Native resume loads the optimizer, EMA, epoch and scheduling state.
        # Never reapply the official initialization or overwrite its mapping report.
        return self.model.train(resume=str(path), pretrained=False, save_dir=str(run), **overrides)

    def train(self, **overrides: Any):
        weight = float(self.config.get("crack_pos_weight", 1.0))
        if weight != 1.0:
            from functools import partial
            from yolo_detector.yolo.crack_loss import install_crack_loss

            self.model.add_callback("on_pretrain_routine_end", partial(install_crack_loss, weight=weight))
            if overrides.get("resume"):
                return self._resume_crack_run(overrides.pop("resume"), weight, overrides)
        train_cfg = dict(self.config.get("train", {}))
        use_weighted_sampler = bool(train_cfg.pop("use_weighted_sampler", False))
        weighted_sampler_reference_data = train_cfg.pop("weighted_sampler_reference_data", str(ORIGINAL_DATASET_DIR))
        train_cfg.update(overrides)
        data_path = resolve_project_path(train_cfg.pop("data", self.config["data"])).resolve()
        project_path = resolve_project_path(self.config.get("project", "yolo_detector/outputs/runs")).resolve()
        project_path.mkdir(parents=True, exist_ok=True)
        use_weighted_sampler = bool(train_cfg.pop("use_weighted_sampler", use_weighted_sampler))
        weighted_sampler_reference_data = train_cfg.pop("weighted_sampler_reference_data", weighted_sampler_reference_data)
        weight_mapping = self.config.get("weight_mapping")
        configured_pretrained = train_cfg.get("pretrained", True)
        pretrained_path = None
        pretrained_source = None
        if isinstance(configured_pretrained, (str, Path)):
            pretrained_path = resolve_project_path(configured_pretrained).resolve()
            pretrained_source = str(configured_pretrained)
            if pretrained_path.is_file():
                pretrained_source = str(pretrained_path)
                train_cfg["pretrained"] = pretrained_source
        elif configured_pretrained and self.model_path.suffix == ".pt":
            pretrained_path = self.model_path
            pretrained_source = str(pretrained_path)
        pretrained = (
            {"path": pretrained_source, "sha256": _sha256(pretrained_path) if pretrained_path is not None else None}
            if pretrained_source is not None else None
        )
        mapping_options = {}
        if weight_mapping is not None:
            from yolo_detector.yolo.weight_mapping import mapped_detection_trainer

            if self.model_path.suffix not in {".yaml", ".yml"} or train_cfg.get("resume"):
                raise ValueError("Explicit weight mapping requires a model YAML and a fresh training run")
            if pretrained_path is None or pretrained_path.suffix != ".pt":
                raise ValueError("Explicit weight mapping requires a .pt file in train.pretrained")
            if not pretrained_path.is_file():
                raise FileNotFoundError(f"YOLO pretrained weights not found: {pretrained_path}")
            expected_hash = weight_mapping.get("source_sha256")
            if expected_hash is not None and pretrained["sha256"] != expected_hash:
                raise ValueError(f"Pretrained weight SHA-256 does not match the configured source: {pretrained_path}")
            mapping_options = {"trainer": mapped_detection_trainer(pretrained_path, weight_mapping), "pretrained": False}
        if use_weighted_sampler:
            install_weighted_sampler_patch(reference_dataset_dir=resolve_project_path(weighted_sampler_reference_data))
        name = str(self.config.get("name", "yolo26_tunnel"))
        exist_ok = bool(self.config.get("exist_ok", False))
        resolved_config = deepcopy(self.config)
        resolved_config.update(
            {
                "model": str(self.model_path),
                "data": str(data_path),
                "project": str(project_path),
                "name": name,
                "exist_ok": exist_ok,
                "train": {
                    **train_cfg,
                    "use_weighted_sampler": use_weighted_sampler,
                },
            }
        )
        if weighted_sampler_reference_data is not None:
            resolved_config["train"]["weighted_sampler_reference_data"] = str(
                resolve_project_path(weighted_sampler_reference_data).resolve()
            )
        self._register_reproducibility_callbacks(
            resolved_config=resolved_config, data_path=data_path, pretrained=pretrained
        )
        print(f"YOLO data yaml: {data_path}")
        print(f"YOLO project dir: {project_path}")
        print(f"YOLO run name: {name}")
        print(f"YOLO exist_ok: {exist_ok}")
        results = self.model.train(
            data=str(data_path),
            project=str(project_path),
            name=name,
            exist_ok=exist_ok,
            **{**train_cfg, **mapping_options},
        )
        trainer = getattr(self.model, "trainer", None)
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir is not None:
            print(f"YOLO save dir: {save_dir}")
            print(f"YOLO best weight: {Path(save_dir) / 'weights' / 'best.pt'}")
            print(f"YOLO last weight: {Path(save_dir) / 'weights' / 'last.pt'}")
        return results
