"""Pseudo-Boolean polynomials: the common currency of every QUBO/HUBO solver here.

``BinaryPolynomial`` maps sorted tuples of distinct variable indices to
coefficients (``x_i^2 = x_i`` is applied on construction), plus an offset::

    f(x) = offset + sum_T c_T * prod_{t in T} x_t,   x in {0, 1}^n

It provides vectorised energy evaluation for batches of bitstrings, exact
single-bit-flip deltas (for local search and polynomial annealing), the
**spin / Ising** form (x = (1 - s) / 2), Qiskit ``SparsePauliOp`` export,
dimod BQM export (degree <= 2), and **Rosenberg quadratization** of
higher-order terms with ancilla variables.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

Term = tuple[int, ...]


def _canon(term: Iterable[int]) -> Term:
    return tuple(sorted(set(int(t) for t in term)))


@dataclass
class BinaryPolynomial:
    n: int
    terms: dict[Term, float] = field(default_factory=dict)
    offset: float = 0.0

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_terms(cls, n: int, items: Iterable[tuple[Iterable[int], float]], offset: float = 0.0,
                   tol: float = 0.0) -> BinaryPolynomial:
        acc: dict[Term, float] = defaultdict(float)
        off = offset
        for term, c in items:
            t = _canon(term)
            if not t:
                off += c
            else:
                acc[t] += c
        return cls(n, {t: v for t, v in acc.items() if abs(v) > tol}, off)

    def add(self, other: BinaryPolynomial, scale: float = 1.0) -> BinaryPolynomial:
        acc: dict[Term, float] = defaultdict(float, self.terms)
        for t, v in other.terms.items():
            acc[t] += scale * v
        return BinaryPolynomial(max(self.n, other.n), {t: v for t, v in acc.items() if v != 0.0},
                                self.offset + scale * other.offset)

    def scaled(self, k: float) -> BinaryPolynomial:
        return BinaryPolynomial(self.n, {t: k * v for t, v in self.terms.items()}, k * self.offset)

    # ------------------------------------------------------------------ inspection
    @property
    def degree(self) -> int:
        return max((len(t) for t in self.terms), default=0)

    def count_by_degree(self) -> dict[int, int]:
        out: dict[int, int] = defaultdict(int)
        for t in self.terms:
            out[len(t)] += 1
        return dict(sorted(out.items()))

    def grouped(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """degree -> (index array (M, d), coefficient array (M,)) - cached."""
        cache = getattr(self, "_grouped", None)
        if cache is not None and cache[0] == len(self.terms):
            return cache[1]
        g: dict[int, list] = defaultdict(lambda: [[], []])
        for t, v in self.terms.items():
            g[len(t)][0].append(t)
            g[len(t)][1].append(v)
        out = {d: (np.asarray(ix, dtype=np.int64).reshape(-1, d), np.asarray(c, dtype=float)) for d, (ix, c) in g.items()}
        object.__setattr__(self, "_grouped", (len(self.terms), out))
        return out

    # ------------------------------------------------------------------ evaluation
    def energy(self, x: np.ndarray) -> np.ndarray:
        """Energies of a batch of bitstrings (S, n) or a single one (n,)."""
        x = np.asarray(x)
        single = x.ndim == 1
        xb = np.atleast_2d(x).astype(np.float64)
        e = np.full(xb.shape[0], self.offset, dtype=float)
        groups = self.grouped()
        widest = max((len(c) for _ix, c in groups.values()), default=1)
        step = max(1, (1 << 22) // widest)  # bound the (rows x terms) temporaries to ~32 MB
        for a in range(0, xb.shape[0], step):
            xa = xb[a:a + step]
            for _d, (ix, c) in groups.items():
                prod = xa[:, ix[:, 0]]
                for j in range(1, ix.shape[1]):
                    prod *= xa[:, ix[:, j]]
                e[a:a + step] += prod @ c
        return e[0] if single else e

    def all_energies(self) -> np.ndarray:
        """Energies of all 2^n states (n <= 22), index = integer with bit i = x_i."""
        if self.n > 22:
            raise ValueError("too many variables for enumeration")
        states = ((np.arange(2**self.n)[:, None] >> np.arange(self.n)) & 1).astype(np.uint8)
        out = np.empty(2**self.n)
        for a in range(0, len(states), 1 << 16):
            out[a:a + (1 << 16)] = self.energy(states[a:a + (1 << 16)])
        return out

    def neighbours(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """For each variable i: (other-index matrix padded with -1, coefficients, arity) of terms containing i."""
        cache = getattr(self, "_nbr", None)
        if cache is not None and cache[0] == len(self.terms):
            return cache[1]
        per: list[list[tuple[Term, float]]] = [[] for _ in range(self.n)]
        for t, v in self.terms.items():
            for i in t:
                per[i].append((tuple(j for j in t if j != i), v))
        out = []
        dmax = max(self.degree - 1, 1)
        for lst in per:
            m = len(lst)
            others = np.full((m, dmax), -1, dtype=np.int64)
            coef = np.empty(m)
            for k, (o, v) in enumerate(lst):
                others[k, :len(o)] = o
                coef[k] = v
            out.append((others, coef, np.array([len(o) for o, _ in lst], dtype=np.int64)))
        object.__setattr__(self, "_nbr", (len(self.terms), out))
        return out

    def flip_delta(self, x: np.ndarray, i: int) -> np.ndarray:
        """Energy change of flipping bit i, for a batch x (S, n)."""
        others, coef, _ = self.neighbours()[i]
        if len(coef) == 0:
            return np.zeros(x.shape[0])
        xb = np.concatenate([x.astype(np.float64), np.ones((x.shape[0], 1))], axis=1)  # index -1 -> 1.0
        prod = np.prod(xb[:, others], axis=2)  # (S, m)
        g = prod @ coef  # d f / d x_i
        return g * (1.0 - 2.0 * x[:, i])

    # ------------------------------------------------------------------ transforms
    def to_ising(self) -> tuple[dict[Term, float], float]:
        """Spin polynomial: x_t = (1 - s_t) / 2. Returns (terms over spins, offset)."""
        acc: dict[Term, float] = defaultdict(float)
        off = self.offset
        for t, v in self.terms.items():
            k = len(t)
            scale = v / (2**k)
            for r in range(k + 1):
                for sub in combinations(t, r):
                    coef = scale * (-1) ** r
                    if r == 0:
                        off += coef
                    else:
                        acc[sub] += coef
        return {t: c for t, c in acc.items() if abs(c) > 1e-15}, off

    def to_sparse_pauli(self) -> Any:
        """Qiskit SparsePauliOp of the Ising Hamiltonian (qubit i = variable i, little-endian labels)."""
        from qiskit.quantum_info import SparsePauliOp

        ising, off = self.to_ising()
        labels = [("I" * self.n, off)]
        for t, c in ising.items():
            lab = ["I"] * self.n
            for q in t:
                lab[self.n - 1 - q] = "Z"
            labels.append(("".join(lab), c))
        return SparsePauliOp.from_list(labels).simplify()

    def to_qubo_arrays(self) -> tuple[np.ndarray, np.ndarray, float]:
        if self.degree > 2:
            raise ValueError("degree > 2: quadratize first")
        q = np.zeros((self.n, self.n))
        lin = np.zeros(self.n)
        for t, v in self.terms.items():
            if len(t) == 1:
                lin[t[0]] += v
            else:
                q[t[0], t[1]] += v
        return q, lin, self.offset

    def to_bqm(self) -> Any:
        import dimod

        if self.degree > 2:
            raise ValueError("degree > 2: quadratize first")
        lin = {i: 0.0 for i in range(self.n)}
        quad = {}
        for t, v in self.terms.items():
            if len(t) == 1:
                lin[t[0]] += v
            else:
                quad[t] = v
        return dimod.BinaryQuadraticModel(lin, quad, self.offset, dimod.BINARY)


@dataclass
class Quadratized:
    poly: BinaryPolynomial  # degree <= 2, n_original + n_ancilla variables
    n_original: int
    pairs: dict[tuple[int, int], int]  # (i, j) -> ancilla index representing x_i x_j
    penalty: float


def quadratize(p: BinaryPolynomial, penalty: float | None = None) -> Quadratized:
    """Rosenberg reduction: repeatedly replace the most frequent pair (i, j) in terms of degree > 2 by an
    ancilla y with penalty M (x_i x_j - 2 x_i y - 2 x_j y + 3 y), which is 0 iff y = x_i x_j and >= M otherwise.

    M defaults to 1 + the sum of |coefficients| of the terms that were rewritten (a sufficient bound:
    breaking y = x_i x_j can never gain more than that)."""
    terms = dict(p.terms)
    n = p.n
    pairs: dict[tuple[int, int], int] = {}
    rewritten_mass = 0.0
    while True:
        high = [t for t in terms if len(t) > 2]
        if not high:
            break
        count: dict[tuple[int, int], int] = defaultdict(int)
        for t in high:
            for a, b in combinations(t, 2):
                count[(a, b)] += 1
        (a, b), _ = max(count.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        y = n
        n += 1
        pairs[(a, b)] = y
        new: dict[Term, float] = defaultdict(float)
        for t, v in terms.items():
            if len(t) > 2 and a in t and b in t:
                rewritten_mass += abs(v)
                nt = _canon([q for q in t if q not in (a, b)] + [y])
                new[nt] += v
            else:
                new[t] += v
        terms = dict(new)
    m = penalty if penalty is not None else 1.0 + rewritten_mass
    acc: dict[Term, float] = defaultdict(float, terms)
    for (a, b), y in pairs.items():
        acc[(a, b)] += m
        acc[_canon((a, y))] += -2 * m
        acc[_canon((b, y))] += -2 * m
        acc[(y,)] += 3 * m
    return Quadratized(BinaryPolynomial(n, {t: v for t, v in acc.items() if v != 0.0}, p.offset), p.n, pairs, m)


def expand_with_ancillas(q: Quadratized, x: np.ndarray) -> np.ndarray:
    """Set every ancilla to the product it represents (the penalty-free assignment)."""
    x = np.atleast_2d(x)
    out = np.zeros((x.shape[0], q.poly.n), dtype=x.dtype)
    out[:, :q.n_original] = x
    for (a, b), y in sorted(q.pairs.items(), key=lambda kv: kv[1]):
        out[:, y] = out[:, a] * out[:, b]
    return out


def poly_from_quadratic(sigma: np.ndarray | None = None, linear: np.ndarray | None = None,
                        coeffs: Mapping[Term, float] | None = None, n: int | None = None) -> BinaryPolynomial:
    """x' S x + l' x (+ extra terms) as a BinaryPolynomial (diagonal of S folded into the linear part)."""
    size = n or (len(sigma) if sigma is not None else len(linear) if linear is not None else 0)
    items: list[tuple[Term, float]] = []
    if sigma is not None:
        for i in range(size):
            items.append(((i,), float(sigma[i, i])))
            for j in range(i + 1, size):
                v = float(sigma[i, j] + sigma[j, i])
                if v != 0.0:
                    items.append(((i, j), v))
    if linear is not None:
        items += [((i,), float(linear[i])) for i in range(size) if linear[i] != 0.0]
    if coeffs:
        items += list(coeffs.items())
    return BinaryPolynomial.from_terms(size, items)
