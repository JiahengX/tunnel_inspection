"""Transfer state only between explicitly paired YOLO layers and Detect branches."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from torch import Tensor, nn


DETECT_BRANCHES = ("cv2", "cv3", "one2one_cv2", "one2one_cv3")


def _layer_index(value: Any, count: int, label: str) -> int:
    if type(value) is not int or not 0 <= value < count:
        raise ValueError(f"{label} index {value!r} is outside [0, {count})")
    return value


def _pairs(
    mapping: dict[str, Any], source: nn.Module, target: nn.Module
) -> list[tuple[str, str, str]]:
    pairs = []
    for source_idx, target_idx in mapping.get("layers", {}).items():
        _layer_index(source_idx, len(source.model), "Source layer")
        _layer_index(target_idx, len(target.model), "Target layer")
        pairs.append((f"model.{source_idx}", f"model.{target_idx}", "layer"))

    detect = mapping.get("detect")
    if detect is not None:
        source_idx = _layer_index(detect["source_layer"], len(source.model), "Source Detect")
        target_idx = _layer_index(detect["target_layer"], len(target.model), "Target Detect")
        source_head, target_head = source.model[source_idx], target.model[target_idx]
        for source_branch, target_branch in detect["branches"].items():
            _layer_index(source_branch, len(source_head.stride), "Source Detect branch")
            _layer_index(target_branch, len(target_head.stride), "Target Detect branch")
            stride = int(source_head.stride[source_branch])
            if stride <= 0 or stride != int(target_head.stride[target_branch]):
                raise ValueError(f"Detect branches {source_branch} → {target_branch} have different strides")
            for family in DETECT_BRANCHES:
                source_list, target_list = getattr(source_head, family, None), getattr(target_head, family, None)
                if not isinstance(source_list, nn.ModuleList) or not isinstance(target_list, nn.ModuleList):
                    raise ValueError(f"Expected unfused Detect heads with {family} branches")
                _layer_index(source_branch, len(source_list), f"Source Detect {family}")
                _layer_index(target_branch, len(target_list), f"Target Detect {family}")
                pairs.append(
                    (
                        f"model.{source_idx}.{family}.{source_branch}",
                        f"model.{target_idx}.{family}.{target_branch}",
                        f"stride {stride}",
                    )
                )
    if not pairs:
        raise ValueError("The weight mapping must select at least one layer or Detect branch")
    target_paths = sorted(target_path for _, target_path, _ in pairs)
    for first, second in zip(target_paths, target_paths[1:]):
        if first == second or second.startswith(first + "."):
            raise ValueError(f"Overlapping target weight mappings: {first} and {second}")
    return pairs


def _state_kind(key: str, parameters: dict[str, nn.Parameter]) -> str:
    return "parameter" if key in parameters else "buffer"


def _reason(
    relative_key: str,
    source_state: dict[str, Tensor],
    target_state: dict[str, Tensor],
    source_modules: dict[str, nn.Module],
    target_modules: dict[str, nn.Module],
) -> str | None:
    if relative_key not in source_state:
        return "missing_source_key"
    if source_state[relative_key].shape != target_state[relative_key].shape:
        return "shape_mismatch"
    if source_state[relative_key].dtype != target_state[relative_key].dtype:
        return "dtype_mismatch"
    owner, _, name = relative_key.rpartition(".")
    if type(source_modules.get(owner)) is not type(target_modules.get(owner)):
        return "module_type_mismatch"
    if name == "num_batches_tracked":
        mean_key = relative_key.removesuffix(name) + "running_mean"
        if mean_key not in source_state or source_state[mean_key].shape != target_state[mean_key].shape:
            return "incompatible_batch_norm_channels"
    return None


def map_pretrained_weights(
    source: nn.Module, target: nn.Module, mapping: dict[str, Any]
) -> dict[str, Any]:
    """Copy compatible tensors to the target and describe what was left initialized."""
    source_state, target_state = source.state_dict(), target.state_dict()
    target_parameters = dict(target.named_parameters())
    selected: dict[str, Tensor] = {}
    used_source = set()
    considered_target = set()
    unused_source_reasons = {}
    groups = []
    skipped = []

    for source_path, target_path, group_type in _pairs(mapping, source, target):
        source_layer, target_layer = source.get_submodule(source_path), target.get_submodule(target_path)
        source_local, target_local = source_layer.state_dict(), target_layer.state_dict()
        source_modules, target_modules = dict(source_layer.named_modules()), dict(target_layer.named_modules())
        moved = []
        omitted = []
        for relative_key, target_tensor in target_local.items():
            source_key, target_key = f"{source_path}.{relative_key}", f"{target_path}.{relative_key}"
            considered_target.add(target_key)
            reason = _reason(relative_key, source_local, target_local, source_modules, target_modules)
            if reason is None and type(source_layer) is not type(target_layer):
                reason = "layer_type_mismatch"
            entry = {
                "source": source_key,
                "target": target_key,
                "kind": _state_kind(target_key, target_parameters),
                "source_shape": list(source_state[source_key].shape) if source_key in source_state else None,
                "target_shape": list(target_tensor.shape),
            }
            if reason is not None:
                entry["reason"] = reason
                omitted.append(entry)
                unused_source_reasons[source_key] = reason
                continue
            selected[target_key] = source_state[source_key]
            used_source.add(source_key)
            moved.append(entry)
        for relative_key in source_local.keys() - target_local.keys():
            unused_source_reasons[f"{source_path}.{relative_key}"] = "missing_target_key"
        groups.append(
            {
                "source": source_path,
                "target": target_path,
                "type": group_type,
                "transferred_count": len(moved),
                "skipped_count": len(omitted),
                "transferred": moved,
                "skipped": omitted,
            }
        )
        skipped.extend(omitted)

    if not selected:
        raise ValueError("No tensors were compatible with the explicit weight mapping")
    unmapped_target = [
        {
            "target": key,
            "kind": _state_kind(key, target_parameters),
            "target_shape": list(tensor.shape),
            "reason": "no_explicit_mapping",
        }
        for key, tensor in target_state.items()
        if key not in considered_target
    ]
    skipped.extend(unmapped_target)
    target.load_state_dict(selected, strict=False)
    transferred_parameters = target_parameters.keys() & selected.keys()
    return {
        "summary": {
            "source_tensors": len(source_state),
            "target_tensors": len(target_state),
            "transferred_tensors": len(selected),
            "transferred_parameter_tensors": len(transferred_parameters),
            "transferred_parameter_elements": sum(target_parameters[key].numel() for key in transferred_parameters),
            "transferred_buffers": len(selected) - len(transferred_parameters),
            "skipped_target_tensors": len(skipped),
            "unused_source_tensors": len(source_state) - len(used_source),
            "target_skip_reasons": dict(Counter(entry["reason"] for entry in skipped)),
        },
        "mappings": groups,
        "unmapped_target": unmapped_target,
        "unused_source": [
            {
                "source": key,
                "source_shape": list(tensor.shape),
                "reason": unused_source_reasons.get(key, "no_explicit_mapping"),
            }
            for key, tensor in source_state.items()
            if key not in used_source
        ],
    }


def mapped_detection_trainer(source_path: Path, mapping: dict[str, Any]):
    """Use the explicit mapping when Ultralytics constructs the training model."""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import load_checkpoint

    class MappedDetectionTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.ddp:
                raise ValueError("Explicit weight mapping requires a single-device training run")
            model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
            source, _ = load_checkpoint(str(source_path))
            self.weight_mapping_report = map_pretrained_weights(source, model, mapping)
            summary = self.weight_mapping_report["summary"]
            print(f"Explicitly transferred {summary['transferred_tensors']}/{summary['target_tensors']} tensors")
            return model

    return MappedDetectionTrainer
