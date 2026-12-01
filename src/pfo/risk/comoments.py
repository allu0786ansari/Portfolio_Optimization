"""Higher co-moments for the HUBO track: co-skewness and co-kurtosis.

    S_ijk  = E[x_i x_j x_k]          (x = r - E r)
    K_ijkl = E[x_i x_j x_k x_l]

have O(N^3) / O(N^4) entries and are very noisy, so (proposal section 7.2):

1. **Single-factor structure** (Martellini & Ziemann 2010; Boudt, Lu & Peeters
   2015): x_i = b_i u + e_i with e independent of u and of each other gives

       S_ijk  = b_i b_j b_k E[u^3] + 1{i=j=k} E[e_i^3]
       K_ijkl = b_i b_j b_k b_l E[u^4]
                + E[u^2] * sum over the 6 index pairs (p,q) of b_p b_q sigma^2_r 1{r=s}
                + idiosyncratic 4th-order terms (E[e_i^4] on i=j=k=l, sigma_i^2 sigma_j^2 on pairs)

   i.e. N (betas) + N (idio. moments) + 3 numbers instead of N^3 or N^4.
2. **Shrinkage** of the sample tensor toward the factor tensor:
   M = delta * M_factor + (1 - delta) * M_sample.
3. **Storage** in unique-index form (i <= j <= k [<= l]) and **sparsification**
   of entries below ``rel_tol * max|M|``.

Portfolio moments from a tensor: m3(w) = S[w,w,w], m4(w) = K[w,w,w,w]
(tested against the moments of the portfolio return series).
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import NamedTuple

import numpy as np


def sample_coskewness(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0)
    return np.einsum("ti,tj,tk->ijk", xc, xc, xc, optimize=True) / len(xc)


def sample_cokurtosis(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0)
    return np.einsum("ti,tj,tk,tl->ijkl", xc, xc, xc, xc, optimize=True) / len(xc)


class FactorFit(NamedTuple):
    beta: np.ndarray
    resid: np.ndarray
    u: np.ndarray


def _single_factor(x: np.ndarray, factor: np.ndarray | None) -> FactorFit:
    xc = x - x.mean(axis=0)
    u = (xc.mean(axis=1) if factor is None else factor - factor.mean())
    beta = xc.T @ u / (u @ u)
    resid = xc - np.outer(u, beta)
    return FactorFit(beta, resid, u)


def factor_coskewness(x: np.ndarray, factor: np.ndarray | None = None) -> np.ndarray:
    """Single-factor co-skewness tensor (factor = equal-weight market if not given)."""
    b, e, u = _single_factor(x, factor)
    m3u = float(np.mean(u**3))
    out = m3u * np.einsum("i,j,k->ijk", b, b, b)
    idx = np.arange(len(b))
    out[idx, idx, idx] += np.mean(e**3, axis=0)
    return out


def factor_cokurtosis(x: np.ndarray, factor: np.ndarray | None = None) -> np.ndarray:
    """Single-factor co-kurtosis tensor."""
    b, e, u = _single_factor(x, factor)
    n = len(b)
    m2u, m4u = float(np.mean(u**2)), float(np.mean(u**4))
    s2 = np.mean(e**2, axis=0)
    out = m4u * np.einsum("i,j,k,l->ijkl", b, b, b, b)
    bb = np.outer(b, b)
    eye = np.eye(n)
    d2 = eye * s2  # sigma^2_r 1{r=s}
    # six pairings: (ij|kl), (ik|jl), (il|jk) and their mirrors
    out += m2u * (np.einsum("ij,kl->ijkl", bb, d2) + np.einsum("kl,ij->ijkl", bb, d2)
                  + np.einsum("ik,jl->ijkl", bb, d2) + np.einsum("jl,ik->ijkl", bb, d2)
                  + np.einsum("il,jk->ijkl", bb, d2) + np.einsum("jk,il->ijkl", bb, d2))
    # idiosyncratic pairs E[e_i^2] E[e_j^2] for i != j, and E[e_i^4] on the diagonal
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            v = s2[i] * s2[j]
            out[i, i, j, j] += v
            out[i, j, i, j] += v
            out[i, j, j, i] += v
    idx = np.arange(n)
    out[idx, idx, idx, idx] += np.mean(e**4, axis=0)
    return out


def shrink(sample: np.ndarray, target: np.ndarray, delta: float) -> np.ndarray:
    return delta * target + (1.0 - delta) * sample


class UniqueTensor(NamedTuple):
    """Symmetric tensor stored by its unique index tuples i <= j <= k (<= l)."""

    n: int
    order: int
    idx: np.ndarray  # (M, order) int
    values: np.ndarray  # (M,)

    @property
    def nnz(self) -> int:
        return int(np.count_nonzero(self.values))


def to_unique(t: np.ndarray) -> UniqueTensor:
    n, order = t.shape[0], t.ndim
    idx = np.array(list(combinations_with_replacement(range(n), order)), dtype=int)
    return UniqueTensor(n, order, idx, t[tuple(idx.T)])


def from_unique(u: UniqueTensor) -> np.ndarray:
    from itertools import permutations

    out = np.zeros((u.n,) * u.order)
    for ix, v in zip(u.idx, u.values, strict=True):
        for perm in set(permutations(ix)):
            out[perm] = v
    return out


def sparsify(u: UniqueTensor, rel_tol: float = 1e-3) -> UniqueTensor:
    vmax = np.abs(u.values).max() if len(u.values) else 0.0
    keep = np.abs(u.values) >= rel_tol * vmax
    return UniqueTensor(u.n, u.order, u.idx[keep], u.values[keep])


def portfolio_m3(s: np.ndarray, w: np.ndarray) -> float:
    return float(np.einsum("ijk,i,j,k->", s, w, w, w))


def portfolio_m4(k: np.ndarray, w: np.ndarray) -> float:
    return float(np.einsum("ijkl,i,j,k,l->", k, w, w, w, w))


def unique_multiplicities(u: UniqueTensor) -> np.ndarray:
    """Number of distinct permutations of each unique index (for sums over the full tensor)."""
    from math import factorial

    out = np.empty(len(u.idx))
    for r, ix in enumerate(u.idx):
        _, counts = np.unique(ix, return_counts=True)
        out[r] = factorial(u.order) / np.prod([factorial(c) for c in counts])
    return out


def portfolio_moment_unique(u: UniqueTensor, w: np.ndarray) -> float:
    """m(w) = sum over unique entries of multiplicity * value * prod w_index."""
    return float(np.sum(unique_multiplicities(u) * u.values * np.prod(w[u.idx], axis=1)))
