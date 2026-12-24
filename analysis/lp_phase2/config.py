"""Constants for the second-round experiments."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_ROOT = ROOT / "analysis"
PHASE1_V2_ROOT = ANALYSIS_ROOT / "phase1_v2"
PHASE2_ROOT = ANALYSIS_ROOT / "phase2"
DATA_FACEBOOK = ROOT / "data" / "facebook_combined.txt.gz"
DATA_LASTFM_EDGES = ROOT / "data" / "lastfm_asia" / "lastfm_asia_edges.csv"
DATA_LASTFM_README = ROOT / "data" / "lastfm_asia" / "README.txt"

DEFAULT_SEEDS = (42, 66, 328)
EVAL_SEED_OFFSET = 10_000
SPLIT_FRACTIONS = (0.6, 0.8, 0.9)

FACEBOOK_EXPECTED = (4039, 88234)
LASTFM_EXPECTED = (7624, 27806)

SETTING_STANDARD = "standard"
SETTING_DEGREE_CORRECTED = "degree_corrected"

CN_GROUPS = ("CN=0", "CN=1-2", "CN>=3")
COMMUNITY_GROUPS = ("intra", "inter")
TOPK_VALUES = (100, 500, 1000, 2000)

OCN_OFFICIAL_COMMIT = "530c142779f3039fd978e97a2e775426d9d3d49f"
REFINED_OFFICIAL_COMMIT = "5bcf00ee42134a31995bbc7bcc5359810aa99b6c"

# Frozen before looking at test metrics: keep 75% of the original 60% structure graph.
MISSING_KEEP_FRACTION = 0.75
NODE_CENTRIC_NODE_FRACTION = 0.20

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
REQUIRED_LASTFM = ["CN", "RA", "node2vec", "GAE-dot", "Refined-GAE-adapted", "Struct-LR", "OCN"]
PROFILE_MODELS = ["RA", "node2vec", "Refined-GAE-adapted", "Struct-LR", "OCN"]
MISSING_MODELS = ["RA", "node2vec", "Refined-GAE-adapted", "OCN", "Struct-LR", "GAE-dot"]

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
    "OCN-Orth": "#0F4D92",
    "OCN-normalizedCN": "#E07A3D",
    "Full-OCN": "#1B9E77",
}
