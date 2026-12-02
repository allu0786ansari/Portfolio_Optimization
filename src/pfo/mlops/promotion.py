"""Champion / challenger promotion (proposal sections 10 strategy level and 13.3).

1. Statistical gate: deflated Sharpe ratio >= 0.95, paired test of the Sharpe
   difference p < 0.05 (stationary bootstrap, one-sided), and >= 5 % Sharpe uplift
   over the champion. Failing challengers are archived with their evidence.
2. Shadow: the challenger computes allocations for >= 2 rebalance cycles without
   affecting outputs.
3. Canary: the challenger serves a fraction of the paper accounts; any alert in the
   rollback list during the canary rolls it back automatically.
4. Promotion: alias switch in the registry, audit record written.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pfo.backtest import stats as S
from pfo.backtest.stats import _stationary_bootstrap
from pfo.mlops.registry import Registry


def sharpe_diff_pvalue(r_ch: np.ndarray, r_champ: np.ndarray, n_boot: int = 2000, block: float = 10.0,
                       seed: int = 0) -> float:
    """One-sided p-value of H0: Sharpe(challenger) <= Sharpe(champion), stationary bootstrap of paired days."""
    a, b = np.asarray(r_ch, float), np.asarray(r_champ, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    obs = S.sharpe_per_period(a) - S.sharpe_per_period(b)
    idx = _stationary_bootstrap(len(a), n_boot, block, np.random.default_rng(seed))
    sa, sb = a[idx], b[idx]
    d = sa.mean(1) / sa.std(1, ddof=1) - sb.mean(1) / sb.std(1, ddof=1)
    # centre the bootstrap distribution under H0 (difference 0)
    return float((1 + np.sum(d - obs >= obs)) / (n_boot + 1))


@dataclass
class GateResult:
    passed: bool
    dsr: float
    p_value: float  # the p-value the gate used (Holm-adjusted within a retrain round)
    uplift: float
    sharpe_challenger: float
    sharpe_champion: float
    reasons: list[str] = field(default_factory=list)
    p_raw: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def statistical_gate(r_ch: np.ndarray, r_champ: np.ndarray, trial_sharpes: list[float], cfg: dict[str, float],
                     n_boot: int = 2000, seed: int = 0) -> GateResult:
    dsr = float(S.deflated_sharpe_ratio(r_ch, trial_sharpes, max(len(trial_sharpes), 2))["dsr"])
    p = sharpe_diff_pvalue(r_ch, r_champ, n_boot, seed=seed)
    s1, s0 = S.sharpe_per_period(r_ch), S.sharpe_per_period(r_champ)
    uplift = (s1 - s0) / abs(s0) if s0 != 0 else (np.inf if s1 > 0 else 0.0)
    reasons = []
    if not dsr >= cfg["dsr_min"]:
        reasons.append(f"DSR {dsr:.3f} < {cfg['dsr_min']}")
    if not p < cfg["paired_p_max"]:
        reasons.append(f"paired p {p:.3f} >= {cfg['paired_p_max']}")
    if not uplift >= cfg["sharpe_uplift_min"]:
        reasons.append(f"Sharpe uplift {uplift:.1%} < {cfg['sharpe_uplift_min']:.0%}")
    return GateResult(not reasons, dsr, p, float(uplift), s1 * np.sqrt(252), s0 * np.sqrt(252), reasons)


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def gate_family(challengers: dict[str, np.ndarray], r_champ: np.ndarray, trial_sharpes: list[float],
                cfg: dict[str, float], n_boot: int = 2000, seed: int = 0) -> dict[str, GateResult]:
    """Gate every challenger of one retrain round; the paired p-values are Holm-adjusted across the round."""
    raw = {k: statistical_gate(v, r_champ, trial_sharpes, cfg, n_boot, seed) for k, v in challengers.items()}
    adj = dict(zip(raw, holm([g.p_value for g in raw.values()]), strict=True))
    out = {}
    for k, g in raw.items():
        reasons = [r for r in g.reasons if not r.startswith("paired p")]
        if not adj[k] < cfg["paired_p_max"]:
            reasons.append(f"paired p (Holm) {adj[k]:.3f} >= {cfg['paired_p_max']}")
        out[k] = GateResult(not reasons, g.dsr, adj[k], g.uplift, g.sharpe_challenger, g.sharpe_champion, reasons,
                            p_raw=g.p_value)
    return out


class Promoter:
    """State machine over the registry: registered -> gated -> shadow -> canary -> promoted / archived / rolled_back."""

    def __init__(self, registry: Registry, cfg: dict[str, Any]) -> None:
        self.reg = registry
        self.cfg = cfg
        self.cycles: dict[str, dict[str, int]] = {}

    def submit(self, model: str, gate: GateResult, actor: str = "retrain") -> str:
        if not gate.passed:
            self.reg.set_status(model, "archived", actor, gate=gate.as_dict())
            return "archived"
        self.reg.set_status(model, "shadow", actor, gate=gate.as_dict())
        self.reg.set_alias("shadow", model, actor, reason="passed statistical gate")
        self.cycles[model] = {"shadow": 0, "canary": 0}
        return "shadow"

    def submit_round(self, models: dict[str, str], gates: dict[str, GateResult], actor: str = "retrain"
                     ) -> dict[str, str]:
        """One retrain round: failing challengers are archived; the passing one with the highest Sharpe enters
        shadow (unless a shadow / canary is already running); other passers are recorded as not selected."""
        out = {}
        busy = bool(self.reg.aliases().get("shadow") or self.reg.aliases().get("canary"))
        passing = sorted((k for k, g in gates.items() if g.passed), key=lambda k: -gates[k].sharpe_challenger)
        for k, g in gates.items():
            if not g.passed:
                out[k] = self.submit(models[k], g, actor)
            elif k == (passing[0] if passing else None) and not busy:
                out[k] = self.submit(models[k], g, actor)
            else:
                self.reg.set_status(models[k], "passed_not_selected", actor, gate=g.as_dict(),
                                    reason="another challenger was selected or a rollout is running")
                out[k] = "passed_not_selected"
        return out

    def on_rebalance(self, active_alerts: list[str], actor: str = "paper-trader") -> list[dict[str, Any]]:
        """Advance shadow / canary by one rebalance cycle; roll back on alerts. Returns the transitions made."""
        out: list[dict[str, Any]] = []
        aliases = self.reg.aliases()
        canary = aliases.get("canary")
        if canary:
            bad = [a for a in active_alerts if a in self.cfg["rollback_on"]]
            if bad:
                self.reg.set_alias("canary", None, actor, reason=f"rollback on alert {bad}")
                self.reg.set_status(canary, "rolled_back", actor, alerts=bad)
                out.append({"model": canary, "to": "rolled_back", "alerts": bad})
            else:
                c = self.cycles.setdefault(canary, {"shadow": 0, "canary": 0})
                c["canary"] += 1
                blocked = [a for a in active_alerts if a in self.cfg.get("block_promotion_on", [])]
                if c["canary"] >= self.cfg["canary_cycles"] and not blocked:
                    old = aliases.get("champion")
                    self.reg.set_alias("champion", canary, actor, reason="canary passed", previous=old)
                    self.reg.set_alias("canary", None, actor, reason="promoted")
                    self.reg.set_status(canary, "champion", actor)
                    if old:
                        self.reg.set_status(old, "retired", actor, replaced_by=canary)
                    out.append({"model": canary, "to": "champion", "previous": old})
        shadow = aliases.get("shadow")
        if shadow and not self.reg.aliases().get("canary"):
            c = self.cycles.setdefault(shadow, {"shadow": 0, "canary": 0})
            c["shadow"] += 1
            if c["shadow"] >= self.cfg["shadow_cycles_min"]:
                self.reg.set_alias("shadow", None, actor, reason="shadow complete")
                self.reg.set_alias("canary", shadow, actor, reason="start canary",
                                   fraction=self.cfg["canary_fraction"])
                self.reg.set_status(shadow, "canary", actor)
                out.append({"model": shadow, "to": "canary"})
        return out
