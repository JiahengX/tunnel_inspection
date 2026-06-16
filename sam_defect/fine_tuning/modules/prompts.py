"""Prompt generation helpers for SAM decoder fine-tuning."""

from __future__ import annotations

import random

import numpy as np


def mask_to_jittered_box(
    mask: np.ndarray,
    rng: random.Random,
    max_jitter: int = 10,
) -> np.ndarray:
    """Create a bounded XYXY box prompt from a binary mask."""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        raise ValueError("Cannot create a box prompt from an empty mask.")

    height, width = mask.shape
    x1 = int(xs.min()) - rng.randint(0, max_jitter)
    y1 = int(ys.min()) - rng.randint(0, max_jitter)
    x2 = int(xs.max()) + rng.randint(0, max_jitter)
    y2 = int(ys.max()) + rng.randint(0, max_jitter)
    return np.asarray(
        [
            np.clip(x1, 0, width - 1),
            np.clip(y1, 0, height - 1),
            np.clip(x2, 0, width - 1),
            np.clip(y2, 0, height - 1),
        ],
        dtype=np.float32,
    )

