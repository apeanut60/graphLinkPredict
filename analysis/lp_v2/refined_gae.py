"""Adapted Refined-GAE / GAE++ featureless model.

Official source: GraphPKU/Refined-GAE commit 5bcf00ee42134a31995bbc7bcc5359810aa99b6c
Featureless entry: train_wo_feat.py
Encoder: model.GCN with linear propagation, residual, optional LayerNorm
Predictor: model.Hadamard_MLPPredictor

This is a PyTorch adaptation because the official code depends on DGL/OGB/CUDA.
It is not a reproduction of the paper's OGB numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
import torch.nn.functional as F

from lp_analysis.data import SplitData, stack_labeled
from lp_analysis.models import adj_tensor


class GraphConv(nn.Module):
    """DGL GraphConv-style layer: add self-loops outside, then D^{-1/2} A D^{-1/2}."""

    def __init__(self, in_feats: int, out_feats: int):
        super().__init__()
        self.linear = nn.Linear(in_feats, out_feats)

    def forward(self, adjacency: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(adjacency, self.linear(feat))


class HadamardMLPPredictor(nn.Module):
    def __init__(self, hidden: int, dropout: float, layers: int = 2, residual: bool = False, norm: bool = False):
        super().__init__()
        if layers < 1:
            raise ValueError("mlp layers must be >= 1")
        self.lins = nn.ModuleList()
        if layers == 1:
            self.lins.append(nn.Linear(hidden, 1))
        else:
            self.lins.append(nn.Linear(hidden, hidden))
            for _ in range(layers - 2):
                self.lins.append(nn.Linear(hidden, hidden))
            self.lins.append(nn.Linear(hidden, 1))
        self.dropout = dropout
        self.residual = residual
        self.norm = norm
        if norm and layers > 1:
            self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers - 1)])

    def forward(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        x = x_i * x_j
        ori = x
        if len(self.lins) == 1:
            return self.lins[0](x).squeeze(-1)
        for i in range(len(self.lins) - 1):
            x = self.lins[i](x)
            if self.residual:
                x = x + ori
            if self.norm:
                x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lins[-1](x).squeeze(-1)


class RefinedGCN(nn.Module):
    def __init__(
        self,
        in_feats: int,
        hidden: int,
        prop_step: int = 2,
        dropout: float = 0.2,
        residual: float = 0.0,
        norm: bool = False,
        relu: bool = False,
    ):
        super().__init__()
        self.conv1 = GraphConv(in_feats, hidden)
        self.conv2 = GraphConv(hidden, hidden)
        self.prop_step = prop_step
        self.residual = residual
        self.norm = norm
        self.relu = relu
        if norm:
            self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(prop_step)])
            self.dp = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _apply_norm_and_activation(self, x: torch.Tensor, i: int) -> torch.Tensor:
        if self.norm:
            x = self.norms[i](x)
        if self.relu:
            x = F.relu(x)
        if self.norm:
            x = self.dp(x)
        return x

    def forward(self, adjacency: torch.Tensor, in_feat: torch.Tensor) -> torch.Tensor:
        ori = in_feat
        hidden = self.conv1(adjacency, in_feat) + self.residual * ori
        for i in range(1, self.prop_step):
            hidden = self._apply_norm_and_activation(hidden, i)
            hidden = self.conv2(adjacency, hidden) + self.residual * ori
        return hidden


class RefinedGAE(nn.Module):
    def __init__(self, n_nodes: int, config: dict):
        super().__init__()
        hidden = int(config["hidden"])
        emb_dim = int(config["emb_dim"])
        if emb_dim != hidden:
            raise ValueError("Residual addition requires emb_dim == hidden")
        self.embedding = nn.Embedding(n_nodes, emb_dim)
        nn.init.orthogonal_(self.embedding.weight)
        self.encoder = RefinedGCN(
            in_feats=emb_dim,
            hidden=hidden,
            prop_step=int(config["prop_step"]),
            dropout=float(config["dropout"]),
            residual=float(config["residual"]),
            norm=bool(config.get("norm", False)),
        )
        self.predictor = HadamardMLPPredictor(
            hidden=hidden,
            dropout=float(config["dropout"]),
            layers=int(config["mlp_layers"]),
            residual=bool(config.get("mlp_res", False)),
            norm=bool(config.get("mlp_norm", False)),
        )

    def encode(self, adjacency: torch.Tensor) -> torch.Tensor:
        return self.encoder(adjacency, self.embedding.weight)

    def decode(self, hidden: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        return self.predictor(hidden[edges[:, 0]], hidden[edges[:, 1]])

    def forward(self, adjacency: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(adjacency), edges)


def _score_numpy(model: RefinedGAE, adjacency, edges: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        hidden = model.encode(adjacency)
        tensor = torch.as_tensor(edges, dtype=torch.long, device=device)
        scores = []
        for start in range(0, len(edges), 4096):
            scores.append(model.decode(hidden, tensor[start : start + 4096]).detach().cpu().numpy())
    return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)


@dataclass
class RefinedGAEModel:
    seed: int
    config: dict
    state_dict: dict
    n_nodes: int
    best_epoch: int
    val_auc: float
    checkpoint_id: str
    adjacency_csr: sp.csr_matrix
    device: str = "cpu"

    def _build(self) -> tuple[RefinedGAE, torch.Tensor]:
        model = RefinedGAE(self.n_nodes, self.config).to(self.device)
        model.load_state_dict(self.state_dict)
        model.eval()
        adjacency = adj_tensor(self.adjacency_csr, self.device)
        return model, adjacency

    def predict(self, edges: np.ndarray) -> np.ndarray:
        model, adjacency = self._build()
        return _score_numpy(model, adjacency, np.asarray(edges, dtype=np.int64), self.device)

    def encode_numpy(self) -> np.ndarray:
        model, adjacency = self._build()
        with torch.no_grad():
            return model.encode(adjacency).detach().cpu().numpy()

    def save_checkpoint(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "seed": self.seed,
                "config": self.config,
                "state_dict": self.state_dict,
                "n_nodes": self.n_nodes,
                "best_epoch": self.best_epoch,
                "val_auc": self.val_auc,
                "checkpoint_id": self.checkpoint_id,
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path, adjacency: sp.csr_matrix, device: str = "cpu") -> "RefinedGAEModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            seed=payload["seed"],
            config=payload["config"],
            state_dict=payload["state_dict"],
            n_nodes=payload["n_nodes"],
            best_epoch=payload["best_epoch"],
            val_auc=payload["val_auc"],
            checkpoint_id=payload["checkpoint_id"],
            adjacency_csr=adjacency,
            device=device,
        )


def fit_refined_gae(split: SplitData, config: dict, device: str = "cpu") -> RefinedGAEModel:
    torch.manual_seed(split.seed)
    np.random.seed(split.seed)
    adjacency = adj_tensor(split.adjacency, device)
    train_pairs, train_labels = stack_labeled(split.train_pos, split.train_neg)
    val_pairs, val_labels = stack_labeled(split.val_pos, split.val_neg)
    model = RefinedGAE(split.n_nodes, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    train_t = torch.as_tensor(train_pairs, dtype=torch.long, device=device)
    y_train = torch.as_tensor(train_labels, dtype=torch.float32, device=device)
    batch_size = int(config["batch_size"])
    best_auc = -1.0
    best_epoch = 0
    best_state = None
    wait = 0
    n_train = len(train_pairs)
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            hidden = model.encode(adjacency)
            logits = model.decode(hidden, train_t[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_train[idx])
            if not torch.isfinite(loss):
                raise RuntimeError("Refined-GAE-adapted produced a non-finite loss")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_scores = _score_numpy(model, adjacency, val_pairs, device)
        auc = float(roc_auc_score(val_labels, val_scores))
        if auc > best_auc + 1e-5:
            best_auc = auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= int(config["patience"]):
            break
    if best_state is None:
        raise RuntimeError("Refined-GAE-adapted failed to record a validation checkpoint")
    checkpoint_id = (
        f"refinedGAE_seed{split.seed}_h{config['hidden']}_L{config['mlp_layers']}_"
        f"ep{best_epoch}"
    )
    return RefinedGAEModel(
        seed=split.seed,
        config=dict(config),
        state_dict=best_state,
        n_nodes=split.n_nodes,
        best_epoch=best_epoch,
        val_auc=best_auc,
        checkpoint_id=checkpoint_id,
        adjacency_csr=split.adjacency,
        device=device,
    )


def count_parameters(n_nodes: int, config: dict) -> int:
    model = RefinedGAE(n_nodes, config)
    return int(sum(p.numel() for p in model.parameters()))
