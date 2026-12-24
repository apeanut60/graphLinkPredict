"""Notebook SVD-LR / GAE scoring, used only to refit missing checkpoints."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.extmath import randomized_svd
from torch import nn
import torch.nn.functional as F

from .config import DIM, EPOCHS, LR, PATIENCE
from .data import SplitData, stack_labeled
from .features import StructuralFeatures


def edge_emb(z: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return z[edges[:, 0]] * z[edges[:, 1]]


def fit_head(x, y):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1, max_iter=300, random_state=0),
    ).fit(x, y)


def adj_tensor(adjacency: sp.csr_matrix, device: str):
    n_nodes = adjacency.shape[0]
    work = adjacency + sp.eye(n_nodes, dtype=np.float32, format="csr")
    inv = 1.0 / np.sqrt(np.asarray(work.sum(1)).ravel())
    work = (sp.diags(inv) @ work @ sp.diags(inv)).tocoo()
    idx = torch.as_tensor(np.vstack([work.row, work.col]), dtype=torch.long, device=device)
    val = torch.as_tensor(work.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(idx, val, (n_nodes, n_nodes), device=device).coalesce()


class GAE(nn.Module):
    def __init__(self, n_nodes: int, dim: int = DIM):
        super().__init__()
        self.emb = nn.Embedding(n_nodes, dim)
        nn.init.normal_(self.emb.weight, std=0.15)
        self.l1 = nn.Linear(dim, dim, bias=False)
        self.l2 = nn.Linear(dim, dim, bias=False)

    def forward(self, adjacency):
        hidden = F.relu(torch.sparse.mm(adjacency, self.l1(self.emb.weight)))
        return torch.sparse.mm(adjacency, self.l2(F.dropout(hidden, 0.15, training=self.training)))


def _dot(z, edges):
    return (z[edges[:, 0]] * z[edges[:, 1]]).sum(1)


def train_gae(split: SplitData, device: str = "cpu"):
    torch.manual_seed(split.seed)
    adjacency = adj_tensor(split.adjacency, device)
    train_pairs, train_labels = stack_labeled(split.train_pos, split.train_neg)
    val_pairs, val_labels = stack_labeled(split.val_pos, split.val_neg)
    train_t = torch.as_tensor(train_pairs, dtype=torch.long, device=device)
    val_t = torch.as_tensor(val_pairs, dtype=torch.long, device=device)
    y_train = torch.as_tensor(train_labels, dtype=torch.float32, device=device)
    model = GAE(split.n_nodes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    best = -1.0
    wait = 0
    best_epoch = 0
    best_emb = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()
        z = model(adjacency)
        F.binary_cross_entropy_with_logits(_dot(z, train_t), y_train).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            z = model(adjacency)
            auc = roc_auc_score(val_labels, _dot(z, val_t).detach().cpu().numpy())
        if auc > best + 1e-5:
            best = float(auc)
            best_emb = z.detach().cpu().numpy().copy()
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
        if wait >= PATIENCE:
            break
    return best_emb, best_epoch, best, model.state_dict()


@dataclass
class FittedModels:
    seed: int
    svd_emb: np.ndarray
    gae_emb: np.ndarray
    gae_epoch: int
    gae_val_auc: float
    svd_head: object
    gae_lr_head: object
    fusion_head: object
    struct_head: object
    gae_state: dict

    @property
    def checkpoint_id(self) -> str:
        return f"refit_seed{self.seed}_gaeEpoch{self.gae_epoch}_dim{self.svd_emb.shape[1]}"


def fit_models(split: SplitData, features: StructuralFeatures, device: str = "cpu") -> FittedModels:
    train_pairs, train_labels = stack_labeled(split.train_pos, split.train_neg)
    u, s, _ = randomized_svd(
        split.adjacency,
        n_components=min(DIM, split.n_nodes - 1),
        n_iter=5,
        random_state=split.seed,
    )
    svd_emb = u * np.sqrt(s)
    svd_head = fit_head(edge_emb(svd_emb, train_pairs), train_labels)
    gae_emb, epoch, val_auc, state = train_gae(split, device=device)
    train_feat = features.transform(train_pairs)
    struct = np.log1p(train_feat[["CN", "RA", "L3-norm"]].to_numpy())
    gae_x = edge_emb(gae_emb, train_pairs)
    return FittedModels(
        seed=split.seed,
        svd_emb=svd_emb,
        gae_emb=gae_emb,
        gae_epoch=epoch,
        gae_val_auc=val_auc,
        svd_head=svd_head,
        gae_lr_head=fit_head(gae_x, train_labels),
        fusion_head=fit_head(np.c_[gae_x, struct], train_labels),
        struct_head=fit_head(struct, train_labels),
        gae_state=state,
    )


def score_learned(models: FittedModels, features: StructuralFeatures, edges: np.ndarray) -> dict[str, np.ndarray]:
    feat = features.transform(edges)
    struct = np.log1p(feat[["CN", "RA", "L3-norm"]].to_numpy())
    gae_x = edge_emb(models.gae_emb, edges)
    svd_x = edge_emb(models.svd_emb, edges)
    return {
        "SVD-LR": models.svd_head.decision_function(svd_x),
        "GAE-dot": gae_x.sum(1),
        "GAE-LR": models.gae_lr_head.decision_function(gae_x),
        "GAE+Struct": models.fusion_head.decision_function(np.c_[gae_x, struct]),
        "Struct-LR": models.struct_head.decision_function(struct),
    }


def save_checkpoint(models: FittedModels, path) -> None:
    payload = {
        "seed": models.seed,
        "svd_emb": models.svd_emb,
        "gae_emb": models.gae_emb,
        "gae_epoch": models.gae_epoch,
        "gae_val_auc": models.gae_val_auc,
        "svd_head": models.svd_head,
        "gae_lr_head": models.gae_lr_head,
        "fusion_head": models.fusion_head,
        "struct_head": models.struct_head,
        "checkpoint_id": models.checkpoint_id,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(payload, handle)


def load_checkpoint(path) -> FittedModels:
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    return FittedModels(
        seed=payload["seed"],
        svd_emb=payload["svd_emb"],
        gae_emb=payload["gae_emb"],
        gae_epoch=payload["gae_epoch"],
        gae_val_auc=payload["gae_val_auc"],
        svd_head=payload["svd_head"],
        gae_lr_head=payload["gae_lr_head"],
        fusion_head=payload["fusion_head"],
        struct_head=payload["struct_head"],
        gae_state={},
    )
