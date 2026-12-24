"""Shared constants matching the original notebook, plus analysis settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "facebook_combined.txt.gz"
HISTORICAL_RESULTS = ROOT / "results" / "facebook"
ANALYSIS_ROOT = ROOT / "analysis"

DATASET_NAME = "Facebook Social Circles"
N_NODES_EXPECTED = 4039
N_EDGES_EXPECTED = 88234
SPLIT_FRACTIONS = (0.6, 0.8, 0.9)
DEFAULT_SEEDS = (42, 66, 328)

DIM = 48
EPOCHS = 80
PATIENCE = 12
LR = 0.01
KATZ = True
THREADS = 4

# Distinct from the split RNG so evaluation resampling is independently recorded.
EVAL_SEED_OFFSET = 10_000
DEGREE_CORRECTED_MAX_ATTEMPT_FACTOR = 2_000
DEGREE_CORRECTED_MIN_ATTEMPTS = 1_000_000

CN_GROUPS = ("CN=0", "CN=1-2", "CN>=3")
MIN_GROUP_FOR_METRIC = 1  # AUC/AP require both classes; counts are always recorded.

TOPK_DEFAULT = 100
LOUVAIN_RESOLUTION = 1.0
LOUVAIN_THRESHOLD = 1e-7

MODELS = [
    "PA",
    "CN",
    "RA",
    "L3",
    "L3-norm",
    "Katz",
    "SVD-LR",
    "GAE-dot",
    "GAE-LR",
    "GAE+Struct",
    "Struct-LR",
]
HEURISTIC_MODELS = ["PA", "CN", "RA", "L3", "L3-norm", "Katz"]
LEARNED_MODELS = ["SVD-LR", "GAE-dot", "GAE-LR", "GAE+Struct", "Struct-LR"]

FAMILY = {
    "PA": "Heuristic",
    "CN": "Heuristic",
    "RA": "Heuristic",
    "L3": "Heuristic",
    "L3-norm": "Heuristic",
    "Katz": "Heuristic",
    "SVD-LR": "Embedding",
    "GAE-dot": "GNN",
    "GAE-LR": "GNN",
    "GAE+Struct": "GNN",
    "Struct-LR": "Structural control",
}

# Stable method colors for all report figures.
METHOD_COLORS = {
    "PA": "#767676",
    "CN": "#0F4D92",
    "RA": "#3775BA",
    "L3": "#42949E",
    "L3-norm": "#2A6F6F",
    "Katz": "#8BCF8B",
    "SVD-LR": "#9A4D8E",
    "GAE-dot": "#E9A6A1",
    "GAE-LR": "#B64342",
    "GAE+Struct": "#C47B17",
    "Struct-LR": "#4D4D4D",
}

SETTING_STANDARD = "standard"
SETTING_DEGREE_CORRECTED = "degree_corrected"

MISSING_REQUESTED_METHODS = {
    "node2vec": "Repository implements SVD-LR as the shallow embedding baseline; node2vec is not present.",
    "Refined-GAE / GAE-tuned": "Repository implements a 2-layer GAE with ID embeddings; Refined-GAE is not present.",
    "OCN": "Repository implements L3-norm as a path-weighting control and states it is not OCN.",
}
