"""OCN context sensitivity and feature-fusion controls."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_phase3.context_eval import run_context_sensitivity
from lp_phase3.fusion import run_fusion


def main():
    print("[context] start", flush=True)
    run_context_sensitivity()
    print("[fusion] start", flush=True)
    run_fusion()
    print("context and fusion complete", flush=True)


if __name__ == "__main__":
    main()
