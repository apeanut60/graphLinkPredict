"""Adapted OCN (official predictor cn5 / CNLinkPredictorOringin).

See analysis/model_integration/ocn_mapping.md. This is not OCNP and not L3-norm.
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


def undirected_csr(n_nodes: int, edges: np.ndarray) -> sp.csr_matrix:
    edges = np.asarray(edges, dtype=np.int64)
    if len(edges) == 0:
        return sp.csr_matrix((n_nodes, n_nodes), dtype=np.float32)
    u, v = edges.T
    data = np.ones(2 * len(edges), dtype=np.float32)
    return sp.csr_matrix((data, (np.r_[u, v], np.r_[v, u])), shape=(n_nodes, n_nodes))


def pairwise_overlap(left: sp.csr_matrix, right: sp.csr_matrix, edges: np.ndarray) -> sp.csr_matrix:
    """Row-wise overlap; values come from the right matrix, matching official adjoverlap."""
    edges = np.asarray(edges, dtype=np.int64)
    left_rows = left[edges[:, 0]]
    right_rows = right[edges[:, 1]]
    mask = left_rows.copy()
    mask.data = np.ones_like(mask.data)
    overlap = right_rows.multiply(mask)
    overlap.eliminate_zeros()
    return overlap.tocsr()


def column_normalize(
    matrix: sp.csr_matrix,
    zero_unit_columns: bool = False,
    col_sum: np.ndarray | None = None,
) -> sp.csr_matrix:
    """Column-sum normalization used by official CNLinkPredictorOringin.

    For cn1, the official code first replaces empty columns with 1, then zeros
    every column whose (possibly replaced) sum equals 1. That quirk is reproduced
    when ``zero_unit_columns=True``. For orthogonalized cn2, empty columns are
    replaced with 1 and remaining columns are divided by their sum.

    If ``col_sum`` is provided, those frozen statistics are used instead of the
    current matrix column sums. This is required for two-pass chunked scoring
    and for the independent reference-context diagnostic.
    """
    if col_sum is None:
        col_sum = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float64)
    else:
        col_sum = np.asarray(col_sum, dtype=np.float64).ravel()
    if zero_unit_columns:
        filled = col_sum.copy()
        filled[filled == 0] = 1.0
        inv = 1.0 / filled
        inv[filled == 1.0] = 0.0
    else:
        filled = col_sum.copy()
        filled[filled == 0] = 1.0
        inv = 1.0 / filled
    return matrix.multiply(inv).tocsr()


def scipy_to_torch_sparse(matrix: sp.csr_matrix, device: str) -> torch.Tensor:
    coo = matrix.tocoo()
    if coo.nnz == 0:
        idx = torch.zeros((2, 0), dtype=torch.long, device=device)
        val = torch.zeros(0, dtype=torch.float32, device=device)
    else:
        idx = torch.as_tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
        val = torch.as_tensor(coo.data, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(idx, val, coo.shape, device=device).coalesce()


def gcn_norm_adjacency(adjacency: sp.csr_matrix) -> sp.csr_matrix:
    n_nodes = adjacency.shape[0]
    work = adjacency + sp.eye(n_nodes, dtype=np.float32, format="csr")
    degree = np.asarray(work.sum(1)).ravel()
    inv = np.zeros_like(degree, dtype=np.float32)
    np.divide(1.0, np.sqrt(degree), out=inv, where=degree > 0)
    return (sp.diags(inv) @ work @ sp.diags(inv)).tocsr()


class OCNEncoder(nn.Module):
    def __init__(self, n_nodes: int, hidden: int, dropout: float, ln: bool):
        super().__init__()
        self.embedding = nn.Embedding(n_nodes, hidden)
        nn.init.orthogonal_(self.embedding.weight)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden) if ln else nn.Identity()

    def forward(self, adjacency: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(self.embedding.weight)
        hidden = torch.sparse.mm(adjacency, hidden)
        return self.norm(hidden)


class OCNPredictor(nn.Module):
    def __init__(
        self,
        hidden: int,
        dropout: float,
        ln: bool,
        tailact: bool,
        beta: float = 1.0,
        variant: str = "full",
    ):
        super().__init__()
        if variant not in {"full", "orth", "normalized", "base"}:
            raise ValueError(f"Unknown OCN variant: {variant}")
        self.variant = variant
        lnfn = (lambda dim: nn.LayerNorm(dim)) if ln else (lambda dim: nn.Identity())

        def tower(in_dim: int, last_linear: bool) -> nn.Sequential:
            layers: list[nn.Module] = [
                nn.Linear(in_dim, hidden),
                nn.Dropout(dropout),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                lnfn(hidden),
                nn.Dropout(dropout),
                nn.ReLU(),
            ]
            if last_linear:
                layers.append(nn.Linear(hidden, hidden))
            return nn.Sequential(*layers)

        self.xcn1lin = tower(hidden, True)
        self.xcn2lin = tower(hidden, True)
        self.xijlin = nn.Sequential(
            nn.Linear(hidden, hidden),
            lnfn(hidden),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Linear(hidden, hidden) if not tailact else nn.Identity(),
        )
        self.lin = nn.Sequential(
            nn.Linear(hidden, hidden),
            lnfn(hidden),
            nn.Dropout(dropout),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.beta = nn.Parameter(torch.tensor([float(beta)]))
        self.alpha = nn.Parameter(torch.ones(3))
        self.register_buffer("innerprod", torch.tensor([0.0]))
        self.ortho_steps = 0
        self.frozen_cn1_col_sum = None
        self.frozen_cn2_col_sum = None
        self.frozen_cn1_scale = None

    def _update_innerprod(self, cn2: sp.csr_matrix, cn1_norm: sp.csr_matrix) -> torch.Tensor:
        if self.training:
            overlap = cn2.multiply(cn1_norm)
            value = float(overlap.sum())
            self.ortho_steps += 1
            beta = 1.0 / self.ortho_steps
            updated = (1.0 - beta) * float(self.innerprod.item()) + beta * value
            self.innerprod.fill_(updated)
        return self.innerprod

    def orthogonalize(self, cn1: sp.csr_matrix, cn2: sp.csr_matrix) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        """Apply the paper ablation definitions on the official cn5 path.

        full: normalize then orthogonalize then normalize (official CNLinkPredictorOringin).
        orth: OCN-Orth, keep orthogonalization and drop normalizedCN weights.
        normalized: OCN-normalizedCN, keep normalizedCN and drop orthogonalization.
        base: project-only control with both components off; raw CN1/CN2 weights.
        """
        if self.variant == "base":
            return cn1.astype(np.float32).tocsr(), cn2.astype(np.float32).tocsr()
        if self.variant == "normalized":
            cn1_use = column_normalize(cn1, zero_unit_columns=True, col_sum=self.frozen_cn1_col_sum)
            cn2_use = column_normalize(cn2, zero_unit_columns=False, col_sum=self.frozen_cn2_col_sum)
            return cn1_use, cn2_use
        if self.variant == "orth":
            cn1_use = cn1.astype(np.float32).tocsr()
            inner = float(self._update_innerprod(cn2, cn1_use).item())
            scale = (
                float(self.frozen_cn1_scale)
                if self.frozen_cn1_scale is not None
                else (float(np.max(np.abs(cn1_use.data))) if cn1_use.nnz else 1.0)
            )
            coeff = inner / scale if scale > 0 else inner
            cn2_ortho = (cn2 - cn1_use.multiply(coeff)).tocsr()
            cn2_ortho.eliminate_zeros()
            return cn1_use, cn2_ortho
        cn1_norm = column_normalize(cn1, zero_unit_columns=True, col_sum=self.frozen_cn1_col_sum)
        inner = float(self._update_innerprod(cn2, cn1_norm).item())
        scale = (
            float(self.frozen_cn1_scale)
            if self.frozen_cn1_scale is not None
            else (float(np.max(np.abs(cn1_norm.data))) if cn1_norm.nnz else 1.0)
        )
        coeff = inner / scale if scale > 0 else inner
        cn2_ortho = (cn2 - cn1_norm.multiply(coeff)).tocsr()
        cn2_ortho.eliminate_zeros()
        cn2_norm = column_normalize(cn2_ortho, zero_unit_columns=False, col_sum=self.frozen_cn2_col_sum)
        return cn1_norm, cn2_norm

    def forward(self, hidden: torch.Tensor, cn1: sp.csr_matrix, cn2: sp.csr_matrix, edges: torch.Tensor) -> torch.Tensor:
        cn1_norm, cn2_norm = self.orthogonalize(cn1, cn2)
        device = hidden.device
        xcn1 = torch.sparse.mm(scipy_to_torch_sparse(cn1_norm, str(device)), hidden)
        xcn2 = torch.sparse.mm(scipy_to_torch_sparse(cn2_norm, str(device)), hidden)
        xij = self.xijlin(hidden[edges[:, 0]] * hidden[edges[:, 1]])
        alpha = torch.sigmoid(self.alpha).cumprod(dim=-1)
        fused = alpha[0] * self.xcn1lin(xcn1) + alpha[1] * self.xcn2lin(xcn2) + self.beta * xij
        return self.lin(fused).squeeze(-1)


class OCNNet(nn.Module):
    def __init__(self, n_nodes: int, config: dict):
        super().__init__()
        hidden = int(config["hiddim"])
        self.encoder = OCNEncoder(n_nodes, hidden, float(config["dropout"]), bool(config.get("ln", True)))
        self.predictor = OCNPredictor(
            hidden,
            float(config["predictor_dropout"]),
            bool(config.get("lnnn", True)),
            bool(config.get("tailact", True)),
            variant=str(config.get("variant", "full")),
        )

    def encode(self, adjacency: torch.Tensor) -> torch.Tensor:
        return self.encoder(adjacency)


def build_cn_pair(adjacency: sp.csr_matrix, adjacency2: sp.csr_matrix, edges: np.ndarray):
    cn1 = pairwise_overlap(adjacency, adjacency, edges)
    cn2 = pairwise_overlap(adjacency, adjacency2, edges)
    return cn1, cn2


def _predict_batches(
    net: OCNNet,
    gcn_adj: torch.Tensor,
    raw_adj: sp.csr_matrix,
    raw_adj2: sp.csr_matrix,
    edges: np.ndarray,
    batch_size: int,
    device: str,
) -> np.ndarray:
    net.eval()
    scores = []
    with torch.no_grad():
        hidden = net.encode(gcn_adj)
        for start in range(0, len(edges), batch_size):
            batch = edges[start : start + batch_size]
            cn1, cn2 = build_cn_pair(raw_adj, raw_adj2, batch)
            edge_t = torch.as_tensor(batch, dtype=torch.long, device=device)
            scores.append(net.predictor(hidden, cn1, cn2, edge_t).detach().cpu().numpy())
    return np.concatenate(scores) if scores else np.zeros(0, dtype=np.float32)


@dataclass
class OCNModel:
    seed: int
    config: dict
    state_dict: dict
    n_nodes: int
    best_epoch: int
    val_auc: float
    checkpoint_id: str
    ortho_steps: int
    adjacency_csr: sp.csr_matrix
    device: str = "cpu"

    def _build(self) -> tuple[OCNNet, torch.Tensor, sp.csr_matrix, sp.csr_matrix]:
        net = OCNNet(self.n_nodes, self.config).to(self.device)
        net.load_state_dict(self.state_dict)
        net.predictor.ortho_steps = self.ortho_steps
        net.eval()
        raw = self.adjacency_csr.tocsr().astype(np.float32)
        raw2 = (raw @ raw).tocsr()
        gcn_adj = scipy_to_torch_sparse(gcn_norm_adjacency(raw), self.device)
        return net, gcn_adj, raw, raw2

    def predict(self, edges: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        net, gcn_adj, raw, raw2 = self._build()
        size = int(self.config["batch_size"] if batch_size is None else batch_size)
        if size <= 0:
            size = max(1, len(edges))
        return _predict_batches(
            net,
            gcn_adj,
            raw,
            raw2,
            np.asarray(edges, dtype=np.int64),
            size,
            self.device,
        )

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
                "ortho_steps": self.ortho_steps,
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path, adjacency: sp.csr_matrix, device: str = "cpu") -> "OCNModel":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            seed=payload["seed"],
            config=payload["config"],
            state_dict=payload["state_dict"],
            n_nodes=payload["n_nodes"],
            best_epoch=payload["best_epoch"],
            val_auc=payload["val_auc"],
            checkpoint_id=payload["checkpoint_id"],
            ortho_steps=payload["ortho_steps"],
            adjacency_csr=adjacency,
            device=device,
        )


def fit_ocn(split: SplitData, config: dict, device: str = "cpu", val_union_pairs: np.ndarray | None = None) -> OCNModel:
    torch.manual_seed(split.seed)
    np.random.seed(split.seed)
    raw = split.adjacency.tocsr().astype(np.float32)
    raw2 = (raw @ raw).tocsr()
    gcn_adj = scipy_to_torch_sparse(gcn_norm_adjacency(raw), device)
    train_pairs, train_labels = stack_labeled(split.train_pos, split.train_neg)
    val_pairs, val_labels = stack_labeled(split.val_pos, split.val_neg)
    net = OCNNet(split.n_nodes, config).to(device)
    optimizer = torch.optim.Adam(
        [
            {"params": net.encoder.parameters(), "lr": float(config["lr_gnn"])},
            {"params": net.predictor.parameters(), "lr": float(config["lr_pred"])},
        ]
    )
    batch_size = int(config["batch_size"])
    n_pos = len(split.train_pos)
    best_auc = -1.0
    best_epoch = 0
    best_state = None
    best_steps = 0
    wait = 0
    for epoch in range(1, int(config["epochs"]) + 1):
        net.train()
        perm = np.random.permutation(n_pos)
        for start in range(0, n_pos, batch_size):
            idx = perm[start : start + batch_size]
            pos = split.train_pos[idx]
            neg = split.train_neg[idx]
            optimizer.zero_grad()
            hidden = net.encode(gcn_adj)
            pos_cn1, pos_cn2 = build_cn_pair(raw, raw2, pos)
            neg_cn1, neg_cn2 = build_cn_pair(raw, raw2, neg)
            pos_t = torch.as_tensor(pos, dtype=torch.long, device=device)
            neg_t = torch.as_tensor(neg, dtype=torch.long, device=device)
            pos_logits = net.predictor(hidden, pos_cn1, pos_cn2, pos_t)
            neg_logits = net.predictor(hidden, neg_cn1, neg_cn2, neg_t)
            loss = -F.logsigmoid(pos_logits).mean() - F.logsigmoid(-neg_logits).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("OCN produced a non-finite loss")
            loss.backward()
            optimizer.step()
        if val_union_pairs is None:
            val_scores = _predict_batches(net, gcn_adj, raw, raw2, val_pairs, batch_size, device)
        else:
            union_scores = _predict_batches(net, gcn_adj, raw, raw2, val_union_pairs, max(1, len(val_union_pairs)), device)
            from lp_analysis.data import pair_keys

            mapping = {
                int(k): float(s)
                for k, s in zip(pair_keys(val_union_pairs, split.n_nodes), union_scores)
            }
            val_scores = np.array([mapping[int(k)] for k in pair_keys(val_pairs, split.n_nodes)], dtype=float)
        auc = float(roc_auc_score(val_labels, val_scores))
        if auc > best_auc + 1e-5:
            best_auc = auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_steps = int(net.predictor.ortho_steps)
            wait = 0
        else:
            wait += 1
        if wait >= int(config["patience"]):
            break
    if best_state is None:
        raise RuntimeError("OCN failed to record a validation checkpoint")
    checkpoint_id = f"ocn_seed{split.seed}_h{config['hiddim']}_ep{best_epoch}"
    return OCNModel(
        seed=split.seed,
        config=dict(config),
        state_dict=best_state,
        n_nodes=split.n_nodes,
        best_epoch=best_epoch,
        val_auc=best_auc,
        checkpoint_id=checkpoint_id,
        ortho_steps=best_steps,
        adjacency_csr=split.adjacency,
        device=device,
    )


def count_parameters(n_nodes: int, config: dict) -> int:
    net = OCNNet(n_nodes, config)
    return int(sum(p.numel() for p in net.parameters()))
