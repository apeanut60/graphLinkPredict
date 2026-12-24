#!/usr/bin/env python3
"""Reproducible entry point for phase-1 Exp 1 and Exp 2."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from lp_analysis.config import DEFAULT_SEEDS, TOPK_DEFAULT  # noqa: E402
from lp_analysis.pipeline import run_phase1  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Run phase-1 degree-bias and structural analyses.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--topk", type=int, default=TOPK_DEFAULT)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    run_phase1(seeds=args.seeds, topk=args.topk, device=args.device)
    print("Phase-1 analysis finished. Outputs are under analysis/.")


if __name__ == "__main__":
    main()
