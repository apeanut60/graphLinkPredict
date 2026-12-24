"""Stage A: freeze degree-matched, hard, validation, and OCN context candidates."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_phase3.candidates import freeze_all
from lp_phase3.config import ALL_SEEDS, ORIGINAL_SEEDS, PHASE3_ROOT


def main():
    PHASE3_ROOT.mkdir(parents=True, exist_ok=True)
    # Freeze original seeds first so later stages can start; extra seeds are also frozen now.
    freeze_all(seeds=ORIGINAL_SEEDS)
    freeze_all(seeds=tuple(s for s in ALL_SEEDS if s not in ORIGINAL_SEEDS))


if __name__ == "__main__":
    main()
