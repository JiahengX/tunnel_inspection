"""Crack-only weighting of assigned foreground BCE, upstream of native reduction."""
from functools import partial
import math

import torch
import ultralytics
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model

from yolo_detector.dataset_config import CLASS_NAMES

CRACK = CLASS_NAMES.index("Crack")


def weight_elements(elements, assigned, foreground, weight):
    """Scale both terms of the soft-label BCE, or its direct derivative."""
    if weight == 1.0:
        return elements
    mask = foreground.bool() & (assigned == CRACK)
    if elements.shape[:-1] != mask.shape or elements.shape[-1] != len(CLASS_NAMES):
        raise RuntimeError("Expected aligned [batch, anchors, classes] BCE and assignment")
    result = elements.clone()
    result[..., CRACK] = torch.where(mask, elements[..., CRACK] * weight, elements[..., CRACK])
    return result


class CrackDetectionLoss(v8DetectionLoss):
    def __init__(self, model, *args, crack_pos_weight=1.0, **kwargs):
        super().__init__(model, *args, **kwargs)
        self.crack_pos_weight = crack_pos_weight

    def get_assigned_targets_and_loss(self, preds, batch):
        if self.crack_pos_weight == 1.0:
            return super().get_assigned_targets_and_loss(preds, batch)

        # Observe the exact native assignment once, including zero-score positives.
        # Hooks are branch-local and removed even if the native loss raises.
        assignment = None
        applied = False

        def capture(module, inputs, output):
            nonlocal assignment
            assignment = output[0], output[3]

        def scale(module, inputs, output):
            nonlocal applied
            if assignment is None or applied:
                raise RuntimeError("Unexpected native BCE call order")
            applied = True
            return weight_elements(output, *assignment, self.crack_pos_weight)

        with self.assigner.register_forward_hook(capture), self.bce.register_forward_hook(scale):
            result = super().get_assigned_targets_and_loss(preds, batch)
        if not applied:
            raise RuntimeError("Native BCE was not observed")
        return result


def criterion_for(model, weight=None):
    weight = float(getattr(model, "crack_pos_weight", 1.0) if weight is None else weight)
    if weight == 1.0:
        return E2ELoss(model)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("crack_pos_weight must be finite and positive")
    if ultralytics.__version__ != "8.4.101" or not model.end2end:
        raise RuntimeError("Crack weighting requires Ultralytics 8.4.101 end-to-end detection")
    if model.names != dict(enumerate(CLASS_NAMES)):
        raise ValueError("Unexpected Crack class ID or dataset order")
    return E2ELoss(model, loss_fn=partial(CrackDetectionLoss, crack_pos_weight=weight))


def install_crack_loss(trainer, *, weight):
    """Run after native resume, class-weight setup and EMA construction."""
    model = unwrap_model(trainer.model)
    criterion = criterion_for(model, weight)
    if trainer.start_epoch:
        previous = model.criterion
        for field in ("updates", "o2m", "o2o"):
            setattr(criterion, field, getattr(previous, field))
    model.criterion = criterion
    model.crack_pos_weight = weight
    # Native checkpoints serialize EMA with criterion stripped. Keep just the
    # scalar on the model for diagnostics and validation of explicit resumes.
    if trainer.ema:
        ema = trainer.ema.ema
        ema.crack_pos_weight = weight
        ema.criterion = criterion_for(model, weight)
