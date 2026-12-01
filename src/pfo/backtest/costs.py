"""Transaction cost models: linear (weight-based, Phase 0) and per-order models for the event engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearCostModel:
    """Cost = ``bps`` basis points per unit of one-way turnover.

    ``turnover = sum(|w_target - w_drifted|)``, so fully replacing a portfolio
    has turnover 2.0 and costs ``2 * bps``. v1's RL reward used 10 bps.
    """

    bps: float = 10.0

    def cost(self, w_from: np.ndarray, w_to: np.ndarray) -> tuple[float, float]:
        turnover = float(np.abs(np.asarray(w_to) - np.asarray(w_from)).sum())
        return turnover, turnover * self.bps / 1e4


# Per-exchange explicit costs per side, in bps of traded value (Phase 1 defaults).
# NSE equity delivery: STT 10 bps each side + stamp duty/exchange/SEBI/GST ~2 bps; discount brokerage ~0.
# US: commission-free brokers; SEC/TAF fees < 0.3 bps; 1 bps keeps a margin.
COMMISSION_BPS: dict[str, float] = {"NSE": 12.0, "NYSE": 1.0}


@dataclass(frozen=True)
class MarketImpactCostModel:
    """Per-trade cost = |V| * m * (commission + spread_mult * spread + k * sigma * sqrt(|V| / ADV)).

    * ``commission``: explicit per-side costs of the asset's exchange (``COMMISSION_BPS``);
    * ``spread``: estimated proportional bid-ask spread (Abdi-Ranaldo), half paid per side;
    * square-root impact: ``sigma`` daily volatility, ``ADV`` average daily traded value
      (same currency as ``V``), ``k`` ~ 1 (Almgren et al. 2005; Toth et al. 2011);
    * ``multiplier`` scales the whole model for sensitivity analysis (0.5x / 1x / 2x).

    Missing spread/sigma fall back to conservative defaults (20 bps, 2.5%); without an
    ADV estimate no impact is charged (only synthetic close-only inputs lack ADV).
    """

    impact_k: float = 1.0
    spread_mult: float = 0.5
    multiplier: float = 1.0
    commission_bps: dict[str, float] | None = None
    default_spread: float = 0.002
    default_sigma: float = 0.025

    def rate(self, value: np.ndarray, exchange: np.ndarray, spread: np.ndarray, sigma: np.ndarray,
             adv: np.ndarray) -> np.ndarray:
        """Cost as a fraction of traded value, per order."""
        comm_map = self.commission_bps or COMMISSION_BPS
        v = np.abs(np.asarray(value, dtype=float))
        comm = np.array([comm_map.get(str(e), 5.0) for e in exchange]) / 1e4
        spr = np.where(np.isfinite(spread) & (spread > 0), spread, self.default_spread)
        sig = np.where(np.isfinite(sigma) & (sigma > 0), sigma, self.default_sigma)
        known = np.isfinite(adv) & (adv > 0)
        participation = np.where(known, v / np.where(known, adv, 1.0), 0.0)
        impact = self.impact_k * sig * np.sqrt(np.clip(participation, 0.0, None))
        return self.multiplier * (comm + self.spread_mult * spr + impact)

    def scaled(self, multiplier: float) -> MarketImpactCostModel:
        return MarketImpactCostModel(self.impact_k, self.spread_mult, multiplier, self.commission_bps,
                                     self.default_spread, self.default_sigma)


@dataclass(frozen=True)
class ProportionalCostModel:
    """Flat ``bps`` per unit of traded value (the share-based twin of ``LinearCostModel``)."""

    bps: float = 10.0

    def rate(self, value: np.ndarray, exchange: np.ndarray, spread: np.ndarray, sigma: np.ndarray,
             adv: np.ndarray) -> np.ndarray:
        return np.full(len(np.asarray(value)), self.bps / 1e4)

    def scaled(self, multiplier: float) -> ProportionalCostModel:
        return ProportionalCostModel(self.bps * multiplier)
