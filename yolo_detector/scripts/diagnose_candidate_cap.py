"""Replay all native candidate budgets, uncapped diagnostics and Dual BN factorial."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from yolo_detector.scripts.diagnose_dual_bn import run


def main(argv=None):
    return run(argv, full=True)


if __name__ == "__main__":
    main()
