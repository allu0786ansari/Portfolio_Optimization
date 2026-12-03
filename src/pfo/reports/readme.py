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


def block_results(s: dict[int, dict[str, Any] | None]) -> str:
    L: list[str] = []
    p3 = s.get(3)
    if p3:
        L += ["**RQ1/RQ2 - research window (walk-forward, net of costs, holdout locked; Phase 3).**", "",
              "| Universe | Window | 1/N Sharpe | Best strategy (Sharpe) | Best signal-fed vs 1/N, monthly p | SPA vs 1/N p | "
              "PBO | RL vs MVO same signals, p |", "|---|---|---|---|---|---|---|---|"]
        for k, u in p3["universes"].items():
            m = u["metrics"]
            best = max(m, key=lambda n: m[n]["sharpe"])
            rq1, rq2, of = u["rq"]["rq1"], u["rq"]["rq2"], u["overfitting"]
            L.append(f"| {UNI.get(k, k)} | {u['evaluation'][0]} -> {u['evaluation'][1]} | {_f(m['equal_weight']['sharpe'])} | "
                     f"{best} ({_f(m[best]['sharpe'])}) | {_f(rq1['vs_equal_weight']['p_value'], 3)} | "
                     f"{_f(of['spa_vs_equal_weight']['p_consistent'], 3)} | {_f(of['pbo']['pbo'])} | "
                     f"{_f(rq2['rl_vs_mvo_same_signals']['p_value'], 3)} |")
        L += ["", "No strategy beats 1/N after costs and multiple-testing control; RL allocators converge to near-1/N "
              "portfolios.", ""]
    p4 = s.get(4)
    if p4:
        h = p4["statistics"]["hypotheses"]
        L += [f"**RQ3 - quantum benchmark (Phase 4, pre-registered, {p4['n_instances']} instances, simulators; "
              "no hardware credentials).** H1 no solver beats simulated annealing on P1/P2: "
              f"{'supported' if h['H1']['supported'] else 'rejected'}; H2 native HUBO no worse than quadratised: "
              f"{'supported' if h['H2']['supported'] else 'rejected'}; H3 classical post-processing closes most of "
              f"every gap: {'supported' if h['H3']['supported'] else 'rejected'}; H4 XY-mixer QAOA more feasible than "
              f"penalty QAOA on P1: {'supported' if h.get('H4', {}).get('supported') else 'rejected'}.", ""]
    p5 = s.get(5)
    if p5:
        pol = {p["policy"]: p for p in p5["policies"]["deployed"]}
        le, ra = pol.get("learned", {}), pol.get("race_all", {})
        L += [f"**RQ4 - hybrid router (Phase 5, {p5['n_heldout']} held-out instances).** Learned policy: median regret "
              f"{_f(le.get('median_regret'), 3, True)}, {_f(le.get('within_1pct'), 1, True)} within 1 %, "
              f"{le.get('infeasible', 'n/a')} infeasible, {_f(le.get('mean_cpu_s'))} CPU-s per request vs "
              f"{_f(ra.get('mean_cpu_s'))} for racing every solver.", ""]
    p6 = s.get(6)
    if p6:
        lt = p6["load_test"]
        L += [f"**RQ5 - operations (Phase 6).** {p6['gate']['checks'][0]}; {p6['gate']['checks'][1]}. Paper vs backtest "
              "daily correlation " + ", ".join(f"{k} {_f(v['check']['daily_corr'], 3)}" for k, v in p6["paper"].items())
              + f"; open-loop load test at {_f(lt.get('target_rps', lt.get('rps')), 0)} rps.", ""]
    p7 = s.get(7)
    if p7:
        u0 = p7.get("unlock") or {}
        L += [f"**Holdout validation (Phase 7, opened once on {str(u0.get('unlocked_utc', ''))[:10]} under pre-registration "
              f"`{p7['prereg_sha256'][:12]}`).**", "", "| Universe | Holdout | 1/N Sharpe | Best (Sharpe) | SPA vs 1/N p | "
              "1/N inside research band |", "|---|---|---|---|---|---|"]
        for k, u in p7["universes"].items():
            m = u["metrics"]
            b = u["best_holdout"]
            L.append(f"| {UNI.get(k, k)} | {u['holdout'][0]} -> {u['holdout'][1]} | {_f(m['equal_weight']['sharpe'])} | "
                     f"{b} ({_f(m[b]['sharpe'])}) | {_f(u['spa_vs_equal_weight']['p_consistent'], 3)} | "
                     f"{'yes' if u['V2']['equal_weight']['inside'] else 'no'} |")
        L += ["", "| Prediction | Result |", "|---|---|"]
        for k, v in p7["predictions"].items():
            L.append(f"| {k} | {v['verdict']} - {v['evidence']} |")
        L.append("")
    else:
        L += ["**Holdout validation (Phase 7):** pending - the holdout (2025-12-01 -> 2026-11-30) is still locked.", ""]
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
    return {"status": block_status(s), "results": block_results(s), "provenance": block_provenance(paths, root)}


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
