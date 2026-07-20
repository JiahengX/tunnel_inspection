#!/usr/bin/env python3
"""Create the original YOLO dataset from LabelMe annotations."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolo_detector.scripts.prepare_yolo_dataset import main


if __name__ == "__main__":
    main()
