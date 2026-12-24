"""Train-graph structural features copied from the original notebook."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import KATZ


def rowdot(left, right, edges, chunk=512):
    out = []
    for i in range(0, len(edges), chunk):
        u, v = edges[i : i + chunk].T
        out.append(np.asarray(left[u].multiply(right[v]).sum(1)).ravel())
    if not out:
        return np.zeros(0, dtype=float)
    return np.concatenate(out).astype(float)


class StructuralFeatures:
    """Heuristic scores computed only from the structure/train adjacency."""

    def __init__(self, adjacency: sp.csr_matrix, katz: bool = KATZ):
        self.A = adjacency.tocsr()
        self.n_nodes = self.A.shape[0]
        self.d = np.asarray(self.A.sum(1)).ravel().astype(float)
        self.A2 = (self.A @ self.A).tocsr()
        inv = np.zeros(self.n_nodes, np.float32)
        np.divide(1.0, self.d, out=inv, where=self.d > 0)
        self.R = (self.A @ sp.diags(inv, format="csr")).tocsr()
        self.H = (self.A @ sp.diags(np.sqrt(inv), format="csr")).tocsr()
        self.B = (self.H @ self.A).tocsr()
        self.beta = 0.8 / max(1.0, float(self.d.max()) if len(self.d) else 1.0)
        self.katz = katz

    def transform(self, edges: np.ndarray) -> pd.DataFrame:
        edges = np.asarray(edges, dtype=np.int64)
        if len(edges) == 0:
            cols = ["PA", "CN", "RA", "L3", "L3-norm"] + (["Katz"] if self.katz else [])
            return pd.DataFrame(columns=cols)
        u, v = edges.T
        cn = rowdot(self.A, self.A, edges)
        l3 = rowdot(self.A2, self.A, edges)
        out = {
            "PA": self.d[u] * self.d[v],
            "CN": cn,
            "RA": rowdot(self.R, self.A, edges),
            "L3": l3,
            "L3-norm": rowdot(self.B, self.H, edges),
        }
        if self.katz:
            out["Katz"] = (
                self.beta**2 * cn
                + self.beta**3 * l3
                + self.beta**4 * rowdot(self.A2, self.A2, edges)
            )
        return pd.DataFrame(out)

    def common_neighbors(self, edges: np.ndarray) -> np.ndarray:
        return np.rint(rowdot(self.A, self.A, np.asarray(edges, dtype=np.int64))).astype(int)
