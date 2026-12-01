"""Hierarchical Risk Parity (Lopez de Prado, 2016).

1. distance d_ij = sqrt((1 - rho_ij) / 2), single-linkage clustering;
2. quasi-diagonalisation: order assets by the dendrogram leaves;
3. recursive bisection: split the ordered list in halves and allocate between
   them inversely to each half's inverse-variance-portfolio variance.

No matrix inversion of the full covariance and no expected returns.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


def _ivp_var(cov: np.ndarray, idx: list[int]) -> float:
    c = cov[np.ix_(idx, idx)]
    ivp = 1.0 / np.diag(c)
    ivp /= ivp.sum()
    return float(ivp @ c @ ivp)


def hrp_weights(cov: np.ndarray) -> np.ndarray:
    n = len(cov)
    if n == 1:
        return np.ones(1)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-16, None))
    corr = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    dist = np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, None))
    np.fill_diagonal(dist, 0.0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), method="single")))
    w = np.ones(n)
    clusters = [order]
    while clusters:
        nxt = []
        for c in clusters:
            if len(c) <= 1:
                continue
            half = len(c) // 2
            left, right = c[:half], c[half:]
            vl, vr = _ivp_var(cov, left), _ivp_var(cov, right)
            alpha = 1.0 - vl / (vl + vr)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
            nxt += [left, right]
        clusters = nxt
    return w / w.sum()
