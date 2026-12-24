"""Constants for the phase-1 v2 repair experiments."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_ROOT = ROOT / "analysis"
PHASE1_V2_ROOT = ANALYSIS_ROOT / "phase1_v2"
DATA_PATH = ROOT / "data" / "facebook_combined.txt.gz"
HISTORICAL_RESULTS = ROOT / "results" / "facebook"

DATASET_NAME = "Facebook Social Circles"
DEFAULT_SEEDS = (42, 66, 328)
EVAL_SEED_OFFSET = 10_000

SETTING_STANDARD = "standard"
SETTING_DEGREE_CORRECTED = "degree_corrected"

CN_GROUPS = ("CN=0", "CN=1-2", "CN>=3")
COMMUNITY_GROUPS = ("intra", "inter")
TOPK_VALUES = (100, 500, 1000)

MODELS = [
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
HEURISTIC_MODELS = ["PA", "CN", "RA", "L3", "L3-norm", "Katz"]
LEGACY_LEARNED = ["SVD-LR", "GAE-dot", "GAE-LR", "GAE+Struct", "Struct-LR"]
NEW_LEARNED = ["node2vec", "Refined-GAE-adapted", "OCN"]
MAIN_COMPARE = ["CN", "RA", "node2vec", "GAE-dot", "Refined-GAE-adapted", "OCN"]

FAMILY = {
    "PA": "Heuristic",
    "CN": "Heuristic",
    "RA": "Heuristic",
    "L3": "Heuristic",
    "L3-norm": "Heuristic",
    "Katz": "Heuristic",
    "SVD-LR": "Embedding",
    "node2vec": "Embedding",
    "GAE-dot": "GNN",
    "GAE-LR": "GNN",
    "Refined-GAE-adapted": "GNN",
    "GAE+Struct": "GNN",
    "Struct-LR": "Structural control",
    "OCN": "Structural GNN",
}

METHOD_COLORS = {
    "PA": "#767676",
    "CN": "#0F4D92",
    "RA": "#3775BA",
    "L3": "#42949E",
    "L3-norm": "#2A6F6F",
    "Katz": "#8BCF8B",
    "SVD-LR": "#9A4D8E",
    "node2vec": "#6A3D9A",
    "GAE-dot": "#E9A6A1",
    "GAE-LR": "#B64342",
    "Refined-GAE-adapted": "#E07A3D",
    "GAE+Struct": "#C47B17",
    "Struct-LR": "#4D4D4D",
    "OCN": "#1B9E77",
}

NODE2VEC_FIXED = {
    "walk_length": 80,
    "num_walks": 10,
    "window": 10,
    "epochs": 5,
    "negative": 5,
    "workers": 1,
    "min_count": 0,
    "sg": 1,
}
NODE2VEC_TRIALS = [
    {"dim": 64, "p": 1.0, "q": 1.0},
    {"dim": 64, "p": 0.5, "q": 1.0},
    {"dim": 64, "p": 1.0, "q": 0.5},
    {"dim": 64, "p": 2.0, "q": 0.5},
    {"dim": 64, "p": 0.5, "q": 2.0},
    {"dim": 128, "p": 1.0, "q": 1.0},
]

REFINED_TRIALS = [
    {
        "emb_dim": 128,
        "hidden": 128,
        "prop_step": 2,
        "mlp_layers": 4,
        "dropout": 0.3,
        "residual": 0.1,
        "lr": 0.001,
        "epochs": 120,
        "patience": 15,
        "batch_size": 2048,
        "mlp_res": True,
        "norm": False,
    },
    {
        "emb_dim": 256,
        "hidden": 256,
        "prop_step": 2,
        "mlp_layers": 4,
        "dropout": 0.3,
        "residual": 0.1,
        "lr": 0.001,
        "epochs": 120,
        "patience": 15,
        "batch_size": 2048,
        "mlp_res": True,
        "norm": False,
    },
]

OCN_TRIALS = [
    {
        "hiddim": 64,
        "mplayers": 1,
        "dropout": 0.1,
        "predictor_dropout": 0.1,
        "lr_gnn": 0.004,
        "lr_pred": 0.002,
        "epochs": 40,
        "patience": 8,
        "batch_size": 1024,
        "ln": True,
        "lnnn": True,
        "tailact": True,
    },
    {
        "hiddim": 128,
        "mplayers": 1,
        "dropout": 0.1,
        "predictor_dropout": 0.1,
        "lr_gnn": 0.004,
        "lr_pred": 0.002,
        "epochs": 40,
        "patience": 8,
        "batch_size": 1024,
        "ln": True,
        "lnnn": True,
        "tailact": True,
    },
]
