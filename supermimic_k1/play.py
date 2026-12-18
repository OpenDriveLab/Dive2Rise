"""Official supermimic/scripts/play.py with the K1 tasks registered first.

Run with the python env that has supermimic + mjlab_research installed:
  python supermimic_k1/play.py SuperMimic-GenCoord-K1 ...
The official play script loads the run from W&B (online). For local checkpoints use
eval_official.py / render_official.py instead.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k1_task  # noqa: E402,F401

from supermimic.scripts.play import main  # noqa: E402

if __name__ == "__main__":
  main()
