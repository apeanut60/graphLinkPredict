#!/usr/bin/env python
"""Run the phase-1 v2 repair experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_v2.pipeline import run_phase1_v2  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_phase1_v2(seeds=args.seeds, device=args.device, resume=not args.no_resume)


if __name__ == "__main__":
    main()
