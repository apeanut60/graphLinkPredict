"""Unified logistic-regression fusion of frozen embeddings and structure features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from lp_analysis.data import stack_labeled
from lp_analysis.metrics import assign_cn_groups, safe_auc_ap
from lp_analysis.models import edge_emb

from .candidates import load_frozen
from .config import MIN_GROUP_NEG, MIN_GROUP_POS, ORIGINAL_SEEDS, PHASE3_ROOT
from .evaluate import setting_candidates
from .load import load_historical_models, load_split_bundle


C_GRID = (0.01, 0.1, 1.0, 10.0)


def _fit_lr(x_train, y_train, x_val, y_val):
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train)
    x_val_s = scaler.transform(x_val)
    best = None
    best_auc = -1.0
    best_c = None
    for c in C_GRID:
        clf = LogisticRegression(C=c, max_iter=2000, solver="lbfgs")
        clf.fit(x_train_s, y_train)
        scores = clf.decision_function(x_val_s)
        auc, _, _, _ = safe_auc_ap(y_val, scores)
        if auc > best_auc:
            best_auc = auc
            best = clf
            best_c = c
    return scaler, best, best_c, best_auc


def _structure_features(features, pairs):
    feat = features.transform(pairs)
    return np.log1p(feat[["CN", "RA", "L3-norm"]].to_numpy())


def run_fusion(datasets=("Facebook", "LastFM"), seeds=ORIGINAL_SEEDS):
    metric_rows = []
    gain_rows = []
    cn_rows = []
    for dataset in datasets:
        for seed in seeds:
            _, split, features = load_split_bundle(dataset, seed)
            models = load_historical_models(dataset, seed, split)
            frozen = load_frozen(dataset, seed)
            cand = setting_candidates(split, frozen)
            embeddings = {
                "node2vec": models["node2vec"].embedding,
                "GAE": models["legacy"].gae_emb,
                "Refined-GAE-adapted": models["refined"].encode_numpy(),
            }
            train_pairs, train_labels = stack_labeled(split.train_pos, split.train_neg)
            val_pairs, val_labels = stack_labeled(split.val_pos, split.val_neg)
            fitted = {}
            x_struct_train = _structure_features(features, train_pairs)
            x_struct_val = _structure_features(features, val_pairs)
            fitted["Struct-LR-control"] = _fit_lr(x_struct_train, train_labels, x_struct_val, val_labels)
            for emb_name, emb in embeddings.items():
                x_e_train = edge_emb(emb, train_pairs)
                x_e_val = edge_emb(emb, val_pairs)
                fitted[f"{emb_name}-Emb"] = _fit_lr(x_e_train, train_labels, x_e_val, val_labels)
                fitted[f"{emb_name}+Struct"] = _fit_lr(
                    np.c_[x_struct_train, x_e_train], train_labels, np.c_[x_struct_val, x_e_val], val_labels
                )
            for setting in ("standard", "degree_corrected", "degree_matched", "hard_cn", "hard_path"):
                pairs, labels = cand[setting]
                x_struct = _structure_features(features, pairs)
                scored = {}
                for name, (scaler, clf, best_c, val_auc) in fitted.items():
                    if name == "Struct-LR-control":
                        x = x_struct
                    elif name.endswith("-Emb"):
                        emb_name = name[: -len("-Emb")]
                        x = edge_emb(embeddings[emb_name], pairs)
                    else:
                        emb_name = name[: -len("+Struct")]
                        x = np.c_[x_struct, edge_emb(embeddings[emb_name], pairs)]
                    scores = clf.decision_function(scaler.transform(x))
                    scored[name] = scores
                    auc, ap, n_pos, n_neg = safe_auc_ap(labels, scores)
                    metric_rows.append(
                        {
                            "dataset": dataset,
                            "split_seed": seed,
                            "setting": setting,
                            "model": name,
                            "auc": auc,
                            "ap": ap,
                            "n_pos": n_pos,
                            "n_neg": n_neg,
                            "best_c": best_c,
                            "val_auc": val_auc,
                        }
                    )
                    groups = assign_cn_groups(features.common_neighbors(pairs))
                    for group in ("CN=0", "CN=1-2", "CN>=3"):
                        mask = groups == group
                        g_auc, g_ap, g_pos, g_neg = safe_auc_ap(labels[mask], scores[mask])
                        if g_pos < MIN_GROUP_POS or g_neg < MIN_GROUP_NEG:
                            g_auc, g_ap = np.nan, np.nan
                        cn_rows.append(
                            {
                                "dataset": dataset,
                                "split_seed": seed,
                                "setting": setting,
                                "model": name,
                                "cn_group": group,
                                "auc": g_auc,
                                "ap": g_ap,
                                "n_pos": g_pos,
                                "n_neg": g_neg,
                            }
                        )
                struct_auc = safe_auc_ap(labels, scored["Struct-LR-control"])[0]
                for emb_name in embeddings:
                    fused_auc = safe_auc_ap(labels, scored[f"{emb_name}+Struct"])[0]
                    emb_auc = safe_auc_ap(labels, scored[f"{emb_name}-Emb"])[0]
                    gain_rows.append(
                        {
                            "dataset": dataset,
                            "split_seed": seed,
                            "setting": setting,
                            "embedding": emb_name,
                            "auc_struct": struct_auc,
                            "auc_embedding": emb_auc,
                            "auc_fused": fused_auc,
                            "delta_embedding_given_struct": fused_auc - struct_auc,
                            "delta_struct_given_embedding": fused_auc - emb_auc,
                        }
                    )
    metrics = pd.DataFrame(metric_rows)
    gains = pd.DataFrame(gain_rows)
    cn = pd.DataFrame(cn_rows)
    out = PHASE3_ROOT / "feature_fusion"
    out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "feature_fusion_metrics.csv", index=False)
    gains.to_csv(out / "embedding_incremental_gain.csv", index=False)
    cn.to_csv(out / "feature_fusion_cn_groups.csv", index=False)
    return metrics, gains, cn
