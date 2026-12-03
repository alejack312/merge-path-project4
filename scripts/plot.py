"""Wrapper so `python scripts/plot.py results/final` works (the path named in PRES-01)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import plot  # noqa: E402

if __name__ == "__main__":
    plot.main()
