"""Official supermimic/scripts/train.py with the K1 tasks registered first.

Run with the python env that has supermimic + mjlab_research installed:
  python supermimic_k1/train.py SuperMimic-GenCoord-K1 ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k1_task  # noqa: E402,F401

from supermimic.scripts.train import main  # noqa: E402

if __name__ == "__main__":
  main()
