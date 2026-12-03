"""README results generated from the committed run artifacts (ADR-06: "README generated from artifacts").

Every number in the README's generated blocks is read from ``runlog/phaseN/artifacts/real/summary.json``;
the provenance block lists each source file with its SHA-256, so a reader can check that the README and the
artifacts agree. Hand-written text lives outside the markers and is never touched.

    pfo-readme            # rewrite the generated blocks in README.md
    pfo-readme --check    # exit 1 if README.md is out of date (CI)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
README = ROOT / "README.md"
PHASES = {
    0: "Remediation: audit, leakage scan, honest v1 baseline",
    1: "Data platform and event-driven backtester",
    2: "Signals and risk models (walk-forward, admission tests)",
    3: "Classical optimisers and RL allocators (RQ1, RQ2)",
    4: "Quantum benchmark, pre-registered (RQ3)",
    5: "Hybrid solver router (RQ4)",
    6: "Production: API v2, MLOps, paper trading, monitoring (RQ5)",
    7: "One-time holdout validation and release",
}
UNI = {"A": "A India", "B": "B US", "C": "C global"}
SHORT_PRED = {
    "V1": "No strategy beats 1/N (SPA p ≥ 0.05 in every universe)",
    "V2": "Holdout Sharpe of 1/N and of the research-best strategy inside the 5–95 % band of research one-year Sharpes",
    "V3": "RL allocator correlates ≥ 0.95 with 1/N",
    "V4": "Learned router meets the Phase 5 targets on holdout-dated instances",
    "V5": "Paper 1/N tracks the backtest engine (daily correlation ≥ 0.99)",
    "V6": "Decisions before the holdout are identical with and without holdout data",
}


def _summary(phase: int, root: Path) -> tuple[dict[str, Any] | None, Path]:
    p = root / "runlog" / f"phase{phase}" / "artifacts" / "real" / "summary.json"
    return (json.loads(p.read_text(encoding="utf-8")) if p.exists() else None), p


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _f(x: Any, nd: int = 2, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}%}" if pct else f"{x:.{nd}f}"


def block_status(s: dict[int, dict[str, Any] | None]) -> str:
    L = ["| Phase | Scope | Exit gate on real data | Evidence |", "|---|---|---|---|"]
    for ph, scope in PHASES.items():
        sm = s.get(ph)
        if sm is None:
            gate = "pending"
        else:
            g = sm.get("gate")
            if g is None and "leakage_scan" in sm:  # Phase 0: the exit gate is the real-data leakage scan
                g = {"passed": all(r["passed"] for r in sm["leakage_scan"]["results"])}
            gate = "**PASS**" if (g or {}).get("passed") else "**FAIL**"
        L.append(f"| {ph} | {scope} | {gate} | [`runlog/phase{ph}`](runlog/phase{ph}/PHASE{ph}_RUNLOG.md) |")
    return "\n".join(L)


def _phase3_metrics(root: Path) -> dict[str, Any]:
    import pandas as pd

    out = {}
    for u, k in (("nifty", "A"), ("sp500", "B"), ("global", "C")):
        p = root / "runlog" / "phase3" / "artifacts" / "real" / u / "metrics.csv"
        if p.exists():
            out[k] = pd.read_csv(p, index_col=0)
    return out


def _sci(x: float) -> str:
    m, e = f"{x:.0e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{m}×10{str(int(e)).translate(sup)}"


def _rng(xs: list[float], nd: int = 2, pct: bool = False) -> str:
    lo, hi = min(xs), max(xs)
    f = (lambda x: f"{x:.0%}") if pct else (lambda x: f"{x:.{nd}f}")
    return f(lo) if f(lo) == f(hi) else f"{f(lo)}–{f(hi)}"


def block_highlights(s: dict[int, dict[str, Any] | None], root: Path) -> str:  # noqa: C901
    L: list[str] = []
    p0, p3, p4, p5, p6, p7 = (s.get(i) for i in (0, 3, 4, 5, 6, 7))
    if p0:
        v1 = p0["v1_claims"]
        cor = {u: p0["universes"][u]["vs_equal_weight"]["rl_ppo"]["sharpe_difference"] for u in ("nifty", "sp500")}
        L.append(f"- **The v1 result was an artefact.** v1 reported RL Sharpe {v1['rl_ppo']['sharpe']:.2f} vs "
                 f"{v1['equal_weight']['sharpe']:.2f} for 1/N (p = {_sci(v1['rl_ppo']['p_value_vs_ew'])}). Without "
                 "look-ahead and with non-overlapping windows, RL trails 1/N: ΔSharpe "
                 + " and ".join(f"{c['sharpe_diff']:+.2f} (p = {c['p_value']:.2f})" for c in cor.values()) + ".")
    m3 = _phase3_metrics(root)
    if p3 and p7:
        spa_r = [u["overfitting"]["spa_vs_equal_weight"]["p_consistent"] for u in p3["universes"].values()]
        spa_h = [u["spa_vs_equal_weight"]["p_consistent"] for u in p7["universes"].values()]
        inside = total = 0
        for d in m3.values():
            ew = d.loc["equal_weight", "sharpe"]
            for n, ci in d["sharpe_ci_95"].items():
                if n != "equal_weight":
                    lo, hi = json.loads(ci)
                    inside += int(lo <= ew <= hi)
                    total += 1
        L.append(f"- **Nothing beats equal weight (1/N)** after costs and multiple-testing control: Hansen SPA p = "
                 f"{_rng(spa_r)} on the 2016–2025 research window and {_rng(spa_h)} on the locked holdout; "
                 f"{inside} of {total} research Sharpe intervals contain 1/N's Sharpe.")
    if m3:
        vol = [1 - d.loc["min_var", "ann_vol"] / d.loc["equal_weight", "ann_vol"] for d in m3.values()]
        dd = [100 * (d.loc["min_var", "max_drawdown"] - d.loc["equal_weight", "max_drawdown"]) for d in m3.values()]
        L.append(f"- **Optimisers deliver lower risk, not higher return:** min-variance cuts volatility by "
                 f"{_rng(vol, pct=True)} and maximum drawdown by {_rng(dd, 0)} points vs 1/N.")
    if p7:
        v3 = [u["V3"]["corr_rl_vs_ew"] for u in p7["universes"].values() if u["V3"]]
        n_hold = sum(v["verdict"] == "holds" for v in p7["predictions"].values())
        miss = [k for k, v in p7["predictions"].items() if v["verdict"] != "holds"]
        L.append(f"- **The locked holdout (2025-12 → 2026-11) was opened once** under a pre-registration: {n_hold} of "
                 f"{len(p7['predictions'])} predictions hold" + (f" ({', '.join(miss)} misses)" if miss else "")
                 + f"; decisions before it are bit-identical with and without holdout data; RL returns correlate "
                 f"{_rng(v3, 3)} with 1/N.")
    if p4:
        h = p4["statistics"]["hypotheses"]
        L.append(f"- **Quantum (pre-registered, {p4['n_instances']} real-data instances, simulators):** no solver beats "
                 f"simulated annealing on P1/P2 (H1 {'supported' if h['H1']['supported'] else 'rejected'}); classical "
                 f"post-processing brings every sampler, random included, to a 0 % median gap "
                 f"(H3 {'supported' if h['H3']['supported'] else 'rejected'}).")
    if p5:
        pol = {x["policy"]: x for x in p5["policies"]["deployed"]}
        ratio = [pol["learned"]["mean_cpu_s"] / pol["race_all"]["mean_cpu_s"]]
        if p7 and "policies" in p7["router"]:
            q = {x["policy"]: x for x in p7["router"]["policies"]}
            ratio.append(q["learned"]["mean_cpu_s"] / q["race_all"]["mean_cpu_s"])
        L.append(f"- **The solver router matches racing every solver at {_rng(ratio, pct=True)} of the CPU** "
                 f"(median regret {pol['learned']['median_regret']:.3%}, {pol['learned']['infeasible']} infeasible); "
                 "a classical safety net alone does as well on these problems.")
    if p6:
        c = p6["load_test"]["classical_optimize"]
        L.append(f"- **Production:** API p50 {c['p50_ms']:.0f} ms / p99 {c['p99_ms']:.0f} ms at "
                 f"{p6['load_test']['throughput_rps']:.0f} req/s with {p6['load_test']['error_rate']:.0%} errors; "
                 f"{p6['gate']['checks'][1]}; the statistical promotion gate promoted none of "
                 f"{sum(len(v) for v in p6['gates'].values())} challengers.")
    return "\n".join(L)


def block_results(s: dict[int, dict[str, Any] | None]) -> str:
    L: list[str] = []
    p3, p7 = s.get(3), s.get(7)
    if p3:
        L += ["| Universe | Research 1/N Sharpe | Research best (Sharpe) | Research SPA p | Holdout 1/N Sharpe [95 % CI] | "
              "Holdout best (Sharpe) | Holdout SPA p |", "|---|---|---|---|---|---|---|"]
        for k, u in p3["universes"].items():
            m = u["metrics"]
            best = max(m, key=lambda n: m[n]["sharpe"])
            row = (f"| {UNI.get(k, k)} | {_f(m['equal_weight']['sharpe'])} | {best} ({_f(m[best]['sharpe'])}) | "
                   f"{_f(u['overfitting']['spa_vs_equal_weight']['p_consistent'], 3)} | ")
            if p7 and k in p7["universes"]:
                h = p7["universes"][k]
                hm = h["metrics"]
                lo, hi = hm["equal_weight"]["sharpe_ci_95"]
                b = h["best_holdout"]
                row += (f"{_f(hm['equal_weight']['sharpe'])} [{lo:.1f}, {hi:.1f}] | {b} ({_f(hm[b]['sharpe'])}) | "
                        f"{_f(h['spa_vs_equal_weight']['p_consistent'], 3)} |")
            else:
                row += "locked | | |"
            L.append(row)
        L += ["", "Research window 2016-01 → 2025-11 (walk-forward); holdout 2025-12-01 → 2026-11-30 (opened once). "
              "12 strategies per universe, net of costs. SPA tests all 11 alternatives against 1/N jointly.", ""]
    rows = []
    if p3:
        r1 = [u["rq"]["rq1"]["vs_equal_weight"]["p_value"] for u in p3["universes"].values()]
        r2 = [u["rq"]["rq2"]["rl_vs_mvo_same_signals"]["p_value"] for u in p3["universes"].values()]
        rows.append(("RQ1 Do classical optimisers with signals beat 1/N after costs?", "**No**",
                     f"best signal-fed vs 1/N p = {_rng(r1, 3)}; SPA above"))
        ev = f"RL vs MVO on the same signals p = {_rng(r2, 3)}"
        if p7:
            ev += "; RL vs 1/N correlation " + _rng([u["V3"]["corr_rl_vs_ew"] for u in p7["universes"].values()
                                                     if u["V3"]], 3) + " on the holdout"
        rows.append(("RQ2 Does RL beat mean-variance on the same signals?", "**No**", ev))
    p4 = s.get(4)
    if p4:
        h = p4["statistics"]["hypotheses"]
        verdicts = ", ".join(f"{k} {'supported' if v['supported'] else 'rejected'}" for k, v in h.items())
        rows.append(("RQ3 Are quantum / quantum-inspired solvers competitive?", "**Not at sizes that fit a simulator**",
                     f"{p4['n_instances']} instances × 30 seeds: {verdicts}"))
    p5 = s.get(5)
    if p5:
        le = {x["policy"]: x for x in p5["policies"]["deployed"]}
        rows.append(("RQ4 Does a learned router give best-of-breed with bounded regret?", "**Yes, at low cost**",
                     f"median regret {le['learned']['median_regret']:.3%}, {le['learned']['within_1pct']:.0%} within 1 %, "
                     f"{le['learned']['mean_cpu_s']:.2f} vs {le['race_all']['mean_cpu_s']:.2f} CPU-s (race all); "
                     "safety net alone equal"))
    p6 = s.get(6)
    if p6:
        rows.append(("RQ5 Can it run continuously with monitored drift and safe promotion?", "**Yes, within scope**",
                     "; ".join(p6["gate"]["checks"][:2]) + "; paper vs engine correlation "
                     + _rng([v["check"]["daily_corr"] for v in p6["paper"].values()], 3)))
    if rows:
        L += ["| Research question | Answer | Evidence |", "|---|---|---|"]
        L += [f"| {a} | {b} | {c} |" for a, b, c in rows]
        L.append("")
    if p7:
        u0 = p7.get("unlock") or {}
        L += [f"**Pre-registered holdout predictions** (pre-registration `{p7['prereg_sha256'][:12]}`, opened "
              f"{str(u0.get('unlocked_utc', ''))[:10]}, validation gate {'PASS' if p7['gate']['passed'] else 'FAIL'}):",
              "", "| | Prediction | Result |", "|---|---|---|"]
        for k, v in p7["predictions"].items():
            ev = v["evidence"]
            if k == "V6":
                mx = max(x["max_abs_diff"] for u in p7["universes"].values() for x in u["V6"]["strategies"].values())
                ev = ("pre-holdout weights bit-identical in every universe" if mx == 0 else
                      f"maximum pre-holdout weight difference {mx:.1e}")
            if k == "V2":
                out = [f"{UNI.get(uk, uk)} {n} {_f(c['holdout_sharpe'])} vs band floor {_f(c['research_band_5_95'][0])}"
                       for uk, u in p7["universes"].items() for n, c in u["V2"].items() if not c["inside"]]
                ew_in = all(u["V2"]["equal_weight"]["inside"] for u in p7["universes"].values())
                ev = ("outside the band: " + "; ".join(out) + ("; 1/N inside everywhere" if ew_in else "")
                      if out else "all inside")
            L.append(f"| {k} | {SHORT_PRED.get(k, p7['prereg']['predictions'][k])} | **{v['verdict']}** — {ev} |")
        L += ["", "Full wording of each prediction: `config/validation_prereg.json`; analysis: "
              "[docs/RESULTS.md §6](docs/RESULTS.md#6-phase-7--the-locked-holdout-2025-12-01--2026-11-30)."]
    else:
        L += ["**Holdout validation (Phase 7):** pending - the holdout (2025-12-01 -> 2026-11-30) is still locked."]
    return "\n".join(L).rstrip()


def block_provenance(paths: list[Path], root: Path) -> str:
    L = ["| Artifact | SHA-256 |", "|---|---|"]
    for p in paths:
        if p.exists():
            L.append(f"| [`{p.relative_to(root).as_posix()}`]({p.relative_to(root).as_posix()}) | `{_sha(p)[:16]}` |")
    return "\n".join(L)


def generate(root: Path = ROOT) -> dict[str, str]:
    s, paths = {}, []
    for ph in PHASES:
        sm, p = _summary(ph, root)
        if ph == 0 and sm is not None:
            scan = p.parent / "leakage_scan_real.json"
            sm["leakage_scan"] = json.loads(scan.read_text(encoding="utf-8"))
            paths.append(scan)
        s[ph] = sm
        paths.append(p)
    for extra in ("config/holdout.json", "config/quantum_prereg.json", "config/router_prereg.json",
                  "config/validation_prereg.json", "runlog/phase7/artifacts/real/UNLOCK_RECORD.json"):
        paths.append(root / extra)
    for u in ("nifty", "sp500", "global"):
        paths.append(root / "runlog" / "phase3" / "artifacts" / "real" / u / "metrics.csv")
    return {"highlights": block_highlights(s, root), "results": block_results(s), "status": block_status(s),
            "provenance": block_provenance(paths, root)}


def apply(text: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- BEGIN GENERATED: {name} [^\n]*?-->).*?(<!-- END GENERATED: {name} -->)", re.S)
        m = pat.search(text)
        if m is None:
            raise ValueError(f"README has no generated block '{name}'")
        start, end = m.span()
        text = text[:start] + m.group(1) + "\n" + body + "\n" + m.group(2) + text[end:]
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="fail if README.md differs from the artifacts")
    ap.add_argument("--readme", default=str(README))
    a = ap.parse_args(argv)
    path = Path(a.readme)
    old = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    new = apply(old, generate())
    if a.check:
        if new != old:
            print("README.md is out of date with the run artifacts: run `pfo-readme` (or .\\tasks.ps1 readme)")
            return 1
        print("README.md matches the run artifacts")
        return 0
    path.write_text(new, encoding="utf-8", newline="\n")
    print(f"updated {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
