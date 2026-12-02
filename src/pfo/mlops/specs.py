"""Strategy specifications stored in the registry -> Strategy objects.

Specs are plain JSON (``{"strategy": "min_var", "max_weight": 0.2}``) so the
registry, the API and the paper trader agree on exactly what runs. Serving uses
the risk-only forms of the Phase 3 optimisers (no walk-forward signal book in
the request path: Phase 2-3 found the signals too weak to matter, and they would
break the latency SLO).
"""

from __future__ import annotations

from typing import Any

from pfo.strategies.base import Strategy
from pfo.strategies.classical import EqualWeight, InverseVol, MinVariance
from pfo.strategies.optimized import HRP, MeanVariance, RiskParity

KNOWN = ("equal_weight", "inverse_vol", "min_var", "risk_parity", "hrp", "mean_variance")


def build_strategy(spec: dict[str, Any]) -> Strategy:
    kind = spec.get("strategy")
    if kind == "equal_weight":
        return EqualWeight()
    if kind == "inverse_vol":
        return InverseVol(int(spec.get("lookback", 63)))
    if kind == "min_var":
        return MinVariance(int(spec.get("lookback", 252)), float(spec.get("max_weight", 0.2)), name="min_var")
    if kind == "risk_parity":
        return RiskParity()
    if kind == "hrp":
        return HRP()
    if kind == "mean_variance":
        return MeanVariance(float(spec.get("gamma", 5.0)))
    raise ValueError(f"unknown strategy {kind!r}; known: {', '.join(KNOWN)}")
