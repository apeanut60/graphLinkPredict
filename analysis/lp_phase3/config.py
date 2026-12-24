"""Frozen phase-3 constants. These rules were fixed before looking at new test metrics."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_ROOT = ROOT / "analysis"
PHASE1_V2_ROOT = ANALYSIS_ROOT / "phase1_v2"
PHASE2_ROOT = ANALYSIS_ROOT / "phase2"
PHASE3_ROOT = ANALYSIS_ROOT / "phase3"

ORIGINAL_SEEDS = (42, 66, 328)
EXTRA_SEEDS = (123, 2026)
ALL_SEEDS = ORIGINAL_SEEDS + EXTRA_SEEDS

SETTING_STANDARD = "standard"
SETTING_DC = "degree_corrected"
SETTING_DM = "degree_matched"
SETTING_HARD_CN = "hard_cn"
SETTING_HARD_PATH = "hard_path"

# Degree-matched expansion schedule. Degree 0 stays in its own bucket at every step.
DM_ABS_TOLERANCES = (0, 1, 2, 4, 8)
DM_MAX_ATTEMPTS_PER_POSITIVE = 4000
DM_SEED_OFFSET = 20_000
VAL_DC_SEED_OFFSET = 11_000
VAL_DM_SEED_OFFSET = 21_000
TEST_DC_SEED_OFFSET = 10_000

HARD_NEGATIVES_PER_POSITIVE = 10
HARD_CN_TOLERANCES = (0, 1, 2)
HARD_DEG_TOLERANCES = (0, 1, 2, 4, 8)
HARD_CN_SEED_OFFSET = 30_000
HARD_PATH_SEED_OFFSET = 40_000
HARD_MAX_ATTEMPTS_PER_POSITIVE = 3000

REFERENCE_CONTEXT_SIZE = 20_000
REFERENCE_SEED_OFFSET = 50_000
REFERENCE_REPLICATES = (0, 1, 2)

MIN_GROUP_POS = 10
MIN_GROUP_NEG = 10

MAIN_MODELS = [
    "PA",
    "CN",
    "RA",
    "L3",
    "L3-norm",
    "Katz",
    "SVD-LR",
    "node2vec",
    "GAE-dot",
    "GAE-LR",
    "Refined-GAE-adapted",
    "GAE+Struct",
    "Struct-LR",
    "OCN",
]
HARD_MODELS = [
    "PA",
    "CN",
    "RA",
    "L3-norm",
    "Katz",
    "node2vec",
    "GAE-dot",
    "Refined-GAE-adapted",
    "Struct-LR",
    "GAE+Struct",
    "OCN",
]
DECOMP_MODELS = ["CN", "RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
SEED_EXTENSION_MODELS = [
    "PA",
    "CN",
    "RA",
    "node2vec",
    "GAE-dot",
    "Refined-GAE-adapted",
    "Struct-LR",
    "GAE+Struct",
    "OCN",
]
CN_GROUPS = ("CN=0", "CN=1-2", "CN>=3")
OCN_VARIANTS = {
    "OCN-Base": "base",
    "OCN-Orth": "orth",
    "OCN-normalizedCN": "normalized",
    "Full-OCN": "full",
}

METHOD_COLORS = {
    "PA": "#767676",
    "CN": "#0F4D92",
    "RA": "#3775BA",
    "L3-norm": "#2A6F6F",
    "Katz": "#8BCF8B",
    "node2vec": "#6A3D9A",
    "GAE-dot": "#E9A6A1",
    "Refined-GAE-adapted": "#E07A3D",
    "GAE+Struct": "#C47B17",
    "Struct-LR": "#4D4D4D",
    "OCN": "#1B9E77",
    "OCN-Base": "#767676",
    "OCN-Orth": "#0F4D92",
    "OCN-normalizedCN": "#E07A3D",
    "Full-OCN": "#1B9E77",
}
