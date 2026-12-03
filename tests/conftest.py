"""Puts the repo root on sys.path so `import plot` works under `python -I -m pytest`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
