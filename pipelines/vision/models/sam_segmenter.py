"""SAM box-prompt segmenter."""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from pipelines.vision.pipeline.schemas import Detection, Segmentation
from sam_defect.decoder_ft.modules.adapter.adapter_utils import attach_adapters, parse_adapter_layers
from sam_defect.decoder_ft.modules.checkpoint import load_adapter_checkpoint
from sam_defect.encoder_ft.modules.checkpoint import load_encoder_ft_checkpoint


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _import_sam():
    try:
        from segment_anything import SamPredictor, sam_model_registry

        return SamPredictor, sam_model_registry
    except ImportError:
        local_sam_repo = PROJECT_ROOT / "sam1_origin"
        if local_sam_repo.exists():
            sys.path.insert(0, str(local_sam_repo))
        from segment_anything import SamPredictor, sam_model_registry

        return SamPredictor, sam_model_registry


def _resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA is unavailable; falling back to CPU.", stacklevel=2)
        return "cpu"
    return device


def _load_checkpoint_metadata(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    return checkpoint if isinstance(checkpoint, dict) else {}


def _parse_adapter_layers(value: str | int | list[int] | tuple[int, ...] | None):
    if value is None:
        return None
    if isinstance(value, str):
        return parse_adapter_layers(value)
    if isinstance(value, int):
        return (value,)
    return tuple(int(layer) for layer in value)


class SAMSegmenter:
    def __init__(
        self,
        model_type: str,
        checkpoint_path: str | Path,
        encoder_checkpoint_path: str | Path | None = None,
        adapter_checkpoint_path: str | Path | None = None,
        adapter_position: str | None = None,
        adapter_layers: str | None = None,
        adapter_bottleneck_dim: int | None = None,
        train_target: str | None = None,
        device: str = "cuda:0",
        multimask_output: bool = False,
    ) -> None:
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")

        SamPredictor, sam_model_registry = _import_sam()
        self.device = _resolve_device(device)
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint))

        if encoder_checkpoint_path is not None:
            encoder_checkpoint = Path(encoder_checkpoint_path)
            if not encoder_checkpoint.exists():
                raise FileNotFoundError(f"Encoder checkpoint not found: {encoder_checkpoint}")
            load_encoder_ft_checkpoint(encoder_checkpoint, sam, "cpu")

        if adapter_checkpoint_path is not None:
            adapter_checkpoint = Path(adapter_checkpoint_path)
            if not adapter_checkpoint.exists():
                raise FileNotFoundError(f"Decoder checkpoint not found: {adapter_checkpoint}")

            metadata = _load_checkpoint_metadata(adapter_checkpoint)
            resolved_train_target = train_target or metadata.get("train_target", "adapter")
            if resolved_train_target == "adapter":
                resolved_layers = adapter_layers
                if resolved_layers is None:
                    resolved_layers = metadata.get("adapter_layers")
                attach_adapters(
                    sam.mask_decoder,
                    adapter_position=adapter_position or metadata.get("adapter_position", "mlp"),
                    bottleneck_dim=adapter_bottleneck_dim
                    or int(metadata.get("adapter_bottleneck_dim") or 64),
                    layer_indices=_parse_adapter_layers(resolved_layers),
                )
            elif resolved_train_target != "output_head":
                raise ValueError(f"Unsupported decoder train target: {resolved_train_target}")

            load_adapter_checkpoint(adapter_checkpoint, sam.mask_decoder, "cpu")

        sam.to(device=self.device)
        sam.eval()
        self.predictor = SamPredictor(sam)
        self.multimask_output = multimask_output

    def segment(self, image_rgb: np.ndarray, detections: list[Detection]) -> tuple[list[Segmentation], dict[str, float]]:
        if not detections:
            return [], {"sam_image_encoder_ms": 0.0, "sam_prompt_decoder_ms": 0.0}

        start_encoder = time.perf_counter()
        self.predictor.set_image(image_rgb)
        encoder_ms = (time.perf_counter() - start_encoder) * 1000.0

        decoder_ms = 0.0
        segments: list[Segmentation] = []
        for det in detections:
            start_decoder = time.perf_counter()
            masks, scores, _ = self.predictor.predict(
                box=np.asarray(det.box_xyxy, dtype=np.float32),
                multimask_output=self.multimask_output,
            )
            decoder_ms += (time.perf_counter() - start_decoder) * 1000.0

            best_idx = int(np.argmax(scores))
            segments.append(
                Segmentation(
                    box_xyxy=det.box_xyxy.astype(np.float32),
                    class_id=det.class_id,
                    class_name=det.class_name,
                    detection_confidence=det.confidence,
                    mask=masks[best_idx].astype(bool),
                    sam_predicted_iou=float(scores[best_idx]),
                )
            )

        return segments, {"sam_image_encoder_ms": encoder_ms, "sam_prompt_decoder_ms": decoder_ms}
