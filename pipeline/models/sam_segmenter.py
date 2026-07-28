"""SAM box-prompt segmenter."""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from pipeline.pipeline.schemas import Detection, Segmentation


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


class SAMSegmenter:
    def __init__(
        self,
        model_type: str,
        checkpoint_path: str | Path,
        device: str = "cuda:0",
        multimask_output: bool = False,
    ) -> None:
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")

        SamPredictor, sam_model_registry = _import_sam()
        self.device = _resolve_device(device)
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint))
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

