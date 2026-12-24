"""Independent Stage-1 checks that do not modify historical tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "analysis" / "final_audit"
PRED = ROOT / "analysis" / "phase3" / "predictions" / "Facebook" / "seed_42" / "standard_context_b.csv.gz"


class AuditRecomputeTests(unittest.TestCase):
    def test_fifty_main_prediction_files_exist(self):
        files = list((ROOT / "analysis" / "phase3" / "predictions").glob("*/*/*_context_b.csv.gz"))
        self.assertEqual(len(files), 50)

    def test_facebook_seed42_struct_lr_auc_matches_frozen_table(self):
        frame = pd.read_csv(PRED)
        auc = float(roc_auc_score(frame["label"], frame["Struct-LR"]))
        table = pd.read_csv(AUDIT / "numerical_verification" / "recomputed_metrics.csv")
        hit = table[
            (table.dataset == "Facebook")
            & (table.seed == 42)
            & (table.setting == "standard")
            & (table.model == "Struct-LR")
        ]
        self.assertEqual(len(hit), 1)
        self.assertLessEqual(abs(auc - float(hit.auc.iloc[0])), 1e-10)

    def test_no_blocker_in_issue_register(self):
        issues = pd.read_csv(AUDIT / "issue_register.csv")
        self.assertFalse((issues.grade == "BLOCKER").any())
        self.assertFalse((issues.grade == "MAJOR").any())


if __name__ == "__main__":
    unittest.main()
