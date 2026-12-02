"""Portfolio problem IR for the Solver Router (proposal section 10.1).

A versioned, JSON-serialisable description of *what* to optimise. The router
decides *how*. Two families:

* ``variables = "continuous"`` (class ``MV``): -mu'w + gamma/2 w'Sigma w (+ kappa |w - w0|_1)
  with a full budget and box bounds; solved by convex adapters.
* ``variables = "integer_lots" | "binary_selection"`` (classes P1-P4 of Phase 4): discrete encodings
  compiled to QUBO / HUBO; solved by exact, heuristic, quantum-inspired and gate-model adapters.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pfo.quantum.ir import PortfolioIR

SCHEMA_VERSION = "pfo.problem/1"


class SLA(BaseModel):
    time_budget_ms: int = Field(default=30_000, gt=0)
    max_cost_usd: float = Field(default=0.0, ge=0)
    mode: Literal["learned", "race", "pinned", "single_best", "cheapest", "fast"] = "learned"
    polish: bool = True


class Provenance(BaseModel):
    data: str = ""
    features: str = ""
    source: str = ""
    seed: int | None = None


class Encoding(BaseModel):
    bits: int = Field(default=1, ge=1, le=6)
    lots: int | None = Field(default=None, gt=0, description="total lots (budget) for integer_lots")


class PortfolioProblem(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=False, extra="forbid")

    schema_version: str = SCHEMA_VERSION
    name: str
    problem_class: Literal["MV", "P1", "P2", "P3", "P4"]
    variables: Literal["continuous", "integer_lots", "binary_selection"]
    universe: list[str]
    as_of: date | None = None
    mu: list[float]
    sigma: list[list[float]]
    coskew: list[float] | None = Field(default=None, description="flattened N^3 co-skewness (P3)")
    cokurt: list[float] | None = Field(default=None, description="flattened N^4 co-kurtosis (P3)")
    risk_aversion: float = 5.0
    theta: tuple[float, float] = (1.0, 1.0)
    cardinality: int | None = None
    encoding: Encoding | None = None
    turnover_kappa: float = 0.0
    w0: list[float] | None = None
    impact_eta: list[float] | None = None
    lower: float = 0.0
    upper: float = 1.0
    sla: SLA = Field(default_factory=SLA)
    provenance: Provenance = Field(default_factory=Provenance)

    @field_validator("sigma")
    @classmethod
    def _square(cls, v: list[list[float]]) -> list[list[float]]:
        n = len(v)
        if any(len(r) != n for r in v):
            raise ValueError("sigma must be square")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> PortfolioProblem:
        n = len(self.universe)
        if len(self.mu) != n or len(self.sigma) != n:
            raise ValueError("mu / sigma must match the universe size")
        if self.problem_class == "MV" and self.variables != "continuous":
            raise ValueError("class MV is continuous")
        if self.problem_class == "P1":
            if self.variables != "binary_selection" or not self.cardinality:
                raise ValueError("P1 needs binary_selection and a cardinality")
            if not 1 <= self.cardinality <= n:
                raise ValueError("cardinality out of range")
        if self.problem_class in ("P2", "P3", "P4"):
            if self.variables != "integer_lots" or self.encoding is None or not self.encoding.lots:
                raise ValueError(f"{self.problem_class} needs integer_lots with encoding.bits and encoding.lots")
            if self.encoding.lots > n * (2**self.encoding.bits - 1):
                raise ValueError("budget exceeds the encodable lots")
        if self.problem_class == "P3" and (self.coskew is None or self.cokurt is None):
            raise ValueError("P3 needs coskew and cokurt")
        if self.problem_class == "MV" and not (self.lower * n <= 1.0 <= self.upper * n):
            raise ValueError("bounds make the budget infeasible")
        return self

    # ------------------------------------------------------------------ conversions
    @property
    def n_assets(self) -> int:
        return len(self.universe)

    @property
    def discrete(self) -> bool:
        return self.problem_class != "MV"

    def arrays(self) -> dict[str, np.ndarray]:
        n = self.n_assets
        out = {"mu": np.asarray(self.mu, float), "sigma": np.asarray(self.sigma, float)}
        if self.coskew is not None:
            out["coskew"] = np.asarray(self.coskew, float).reshape(n, n, n)
        if self.cokurt is not None:
            out["cokurt"] = np.asarray(self.cokurt, float).reshape(n, n, n, n)
        out["w0"] = np.asarray(self.w0, float) if self.w0 is not None else np.full(n, 1.0 / n)
        return out

    def to_ir(self) -> PortfolioIR:
        if not self.discrete:
            raise ValueError("continuous problems have no discrete IR")
        a = self.arrays()
        kw: dict = {"name": self.name, "problem": self.problem_class, "tickers": list(self.universe), "mu": a["mu"],
                    "sigma": a["sigma"], "gamma": self.risk_aversion, "meta": {"source": self.provenance.source}}
        if self.problem_class == "P1":
            kw.update(k=self.cardinality, theta=tuple(self.theta))
        else:
            assert self.encoding is not None
            kw.update(bits=self.encoding.bits, lots=self.encoding.lots)
        if self.problem_class == "P2":
            kw.update(kappa=self.turnover_kappa, w0=a["w0"])
        if self.problem_class == "P3":
            kw.update(coskew=a["coskew"], cokurt=a["cokurt"])
        if self.problem_class == "P4":
            kw.update(w0=a["w0"], eta=np.asarray(self.impact_eta if self.impact_eta is not None else
                                                 np.zeros(self.n_assets), float))
        return PortfolioIR(**kw)

    @classmethod
    def from_ir(cls, ir: PortfolioIR, sla: SLA | None = None, as_of: date | None = None) -> PortfolioProblem:
        kw: dict = {"name": ir.name, "problem_class": ir.problem, "universe": list(ir.tickers),
                    "mu": np.asarray(ir.mu).tolist(), "sigma": np.asarray(ir.sigma).tolist(),
                    "risk_aversion": float(ir.gamma), "as_of": as_of,
                    "provenance": Provenance(source=str(ir.meta.get("source", "")))}
        if ir.problem == "P1":
            kw.update(variables="binary_selection", cardinality=int(ir.k), theta=tuple(float(t) for t in ir.theta))
        else:
            kw.update(variables="integer_lots", encoding=Encoding(bits=int(ir.bits), lots=int(ir.lots)))
        if ir.problem == "P2":
            kw.update(turnover_kappa=float(ir.kappa), w0=np.asarray(ir.w0).tolist())
        if ir.problem == "P3":
            kw.update(coskew=np.asarray(ir.coskew).ravel().tolist(), cokurt=np.asarray(ir.cokurt).ravel().tolist())
        if ir.problem == "P4":
            kw.update(w0=np.asarray(ir.w0).tolist(), impact_eta=np.asarray(ir.eta).tolist())
        if sla is not None:
            kw["sla"] = sla
        return cls(**kw)

    def objective_w(self, w: np.ndarray) -> np.ndarray:
        """Continuous objective (class MV) for weight rows (S, N)."""
        a = self.arrays()
        w = np.atleast_2d(w)
        val = -(w @ a["mu"]) + 0.5 * self.risk_aversion * np.einsum("si,ij,sj->s", w, a["sigma"], w)
        if self.turnover_kappa:
            val = val + self.turnover_kappa * np.abs(w - a["w0"]).sum(axis=1)
        return val
