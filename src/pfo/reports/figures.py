"""Figures for the README and docs/RESULTS.md, drawn only from the committed run artifacts.

    pfo-figures                  # writes docs/figures/*.png   (needs the ``docs`` extra: matplotlib)

Style: light surface, one categorical hue per highlighted entity (1/N is always slot 1, blue), every other
series a recessive gray, direct labels on highlighted series, one y-axis per panel.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "runlog"
OUT = ROOT / "docs" / "figures"

# reference categorical slots (validated: all-pairs CVD dE >= 12.6 for the first three)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, GRAY_LIGHT = "#b4b4b4", "#e4e4e4"
INK, INK_2, GRID = "#191919", "#666666", "#ececec"
HALO = {"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.9}
HOLDOUT = ("2025-12-01", "2026-11-30")
UNI = {"nifty": "A · India (INR)", "sp500": "B · US (USD)", "global": "C · Global (USD)"}
KEY = {"nifty": "A", "sp500": "B", "global": "C"}


def _style() -> Any:
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.use("Agg")
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.edgecolor": GRAY_LIGHT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 9, "lines.solid_capstyle": "round",
    })
    return plt


def _title(fig: Any, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.985, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.935, subtitle, fontsize=9.5, color=INK_2, va="top")


def _source(fig: Any, text: str) -> None:
    fig.text(0.01, 0.01, f"Source: {text}", fontsize=7.5, color=INK_2, va="bottom")


def _json(p: str) -> dict[str, Any]:
    return json.loads((ART / p).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------- 1
def fig_equity(plt: Any) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=False)
    hi = {"equal_weight": (BLUE, "1/N"), "min_var": (ORANGE, "min-var"), "rl_allocator": (AQUA, "RL allocator")}
    for ax, u in zip(axes, UNI, strict=True):
        eq = pd.read_csv(ART / f"phase7/artifacts/real/{u}/equity_full.csv", index_col=0, parse_dates=True)
        eq = eq / eq.iloc[0]
        ax.axvspan(pd.Timestamp(HOLDOUT[0]), pd.Timestamp(HOLDOUT[1]), color="#f3f3f3", zorder=0, lw=0)
        for c in eq.columns:
            if c not in hi:
                ax.plot(eq.index, eq[c], color=GRAY, lw=0.9, alpha=0.7, zorder=1)
        ends = []
        for c, (col, lab) in hi.items():
            s = eq[c].dropna()
            ax.plot(s.index, s, color=col, lw=2, zorder=3)
            ends.append([s.iloc[-1], lab, col])
        ends.sort(key=lambda e: e[0])
        for i in range(1, len(ends)):  # keep direct labels apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] * 1.09)
        for y, lab, col in ends:
            ax.annotate(lab, (eq.index[-1], y), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK, fontweight="bold")
            ax.plot([eq.index[-1]], [y], marker="o", ms=4, color=col, zorder=4, clip_on=False)
        ax.set_yscale("log")
        import matplotlib.dates as mdates

        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_title(UNI[u], loc="left")
        ax.set_xlim(eq.index[0], eq.index[-1] + pd.Timedelta(days=30))
        ticks = [1, 1.5, 2, 3, 4, 6]
        ax.set_yticks([t for t in ticks if t <= eq.max().max() * 1.1])
        ax.set_yticklabels([f"{t:g}×" for t in ticks if t <= eq.max().max() * 1.1])
        ax.minorticks_off()
        ax.text(pd.Timestamp("2026-06-01"), ax.get_ylim()[0] * 1.03, "holdout", ha="center", va="bottom",
                fontsize=8, color=INK_2)
    axes[0].set_ylabel("growth of 1 (log scale), net of costs")
    _title(fig, "Ten years of walk-forward research plus the locked holdout: no strategy pulls ahead of 1/N",
           "Growth of 1 from 2016-01 to 2026-11, 12 strategies per universe (gray = the other nine). "
           "Shaded: holdout 2025-12 → 2026-11, opened once.")
    _source(fig, "runlog/phase7/artifacts/real/<universe>/equity_full.csv (Phase 3 pipeline, Phase 3 settings)")
    fig.subplots_adjust(left=0.06, right=0.91, top=0.82, bottom=0.11, wspace=0.45)
    return _save(fig, "equity_curves.png")


# ---------------------------------------------------------------------------------------------- 2
def fig_research_vs_holdout(plt: Any) -> Path:
    from scipy.stats import spearmanr

    s = _json("phase7/artifacts/real/summary.json")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
    for ax, (u, key) in zip(axes, KEY.items(), strict=True):
        v = s["universes"][key]
        names = list(v["metrics"])
        x = np.array([v["research_sharpe"][n]["sharpe"] for n in names])
        y = np.array([v["metrics"][n]["sharpe"] for n in names])
        rho = spearmanr(x, y).statistic
        ax.axhline(0, color=GRAY_LIGHT, lw=1)
        ax.plot([0.45, 1.25], [0.45, 1.25], color=GRAY, lw=1, ls=(0, (4, 3)))
        ax.text(1.25, 1.28, "same as research", fontsize=7.5, color=INK_2, ha="right", va="bottom")
        ax.set_xlim(0.45, 1.42)
        others = [i for i, n in enumerate(names) if n not in ("equal_weight", v["research_best"])]
        ax.scatter(x[others], y[others], s=40, color=GRAY, edgecolor="white", lw=1.5, zorder=2)
        rb = names.index(v["research_best"])
        ew = names.index("equal_weight")
        if rb != ew:
            ax.scatter(x[rb], y[rb], s=70, color=ORANGE, edgecolor="white", lw=2, zorder=3)
            ax.annotate(f"research-best\n({names[rb].replace('_', '-')})", (x[rb], y[rb]), xytext=(9, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=8, color=INK)
        ax.scatter(x[ew], y[ew], s=70, color=BLUE, edgecolor="white", lw=2, zorder=4)
        if rb == ew:  # empty space to the right of the best research Sharpe
            ax.annotate("1/N\n(also research-best)", (x[ew], y[ew]), xytext=(9, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8.5, color=INK, fontweight="bold")
        else:
            ax.annotate("1/N", (x[ew], y[ew]), xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8.5, color=INK, fontweight="bold")
        ax.set_title(UNI[u], loc="left")
        ax.text(0.02, 0.97, f"rank correlation {rho:+.2f}", transform=ax.transAxes, fontsize=8.5, color=INK_2,
                va="top")
        ax.set_xlabel("Sharpe, research window 2016-01 → 2025-11")
    axes[0].set_ylabel("Sharpe, holdout 2025-12 → 2026-11")
    _title(fig, "In two of three markets the research ranking said nothing about the holdout year",
           "Each dot is one of 12 strategies (net of costs). One-year holdout Sharpe 95 % CIs are about ±2, "
           "so vertical spread is mostly noise.")
    _source(fig, "runlog/phase7/artifacts/real/summary.json (research and holdout Sharpe from one pipeline run)")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.14, wspace=0.08)
    return _save(fig, "research_vs_holdout.png")


# ---------------------------------------------------------------------------------------------- 3
def fig_sharpe_ci(plt: Any) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0), sharex=True)
    for ax, u in zip(axes, UNI, strict=True):
        d = pd.read_csv(ART / f"phase3/artifacts/real/{u}/metrics.csv", index_col=0).sort_values("sharpe")
        ci = d["sharpe_ci_95"].apply(json.loads)
        yy = np.arange(len(d))
        ew = d.loc["equal_weight", "sharpe"]
        ax.axvline(ew, color=BLUE, lw=1, ls=(0, (4, 3)), zorder=1)
        for i, (n, row) in enumerate(d.iterrows()):
            lo, hi = ci[n]
            col = BLUE if n == "equal_weight" else INK_2
            ax.plot([lo, hi], [i, i], color=BLUE if n == "equal_weight" else GRAY, lw=2, zorder=2)
            ax.plot([row["sharpe"]], [i], "o", ms=6, color=col, mec="white", mew=1.5, zorder=3)
        ax.set_yticks(yy)
        ax.set_yticklabels([n.replace("_", "-") for n in d.index], fontsize=8.5)
        for lab in ax.get_yticklabels():
            if lab.get_text() == "equal-weight":
                lab.set_color(INK)
                lab.set_fontweight("bold")
        ax.grid(axis="y", visible=False)
        ax.set_title(UNI[u], loc="left")
        ax.set_xlabel("annualised Sharpe with 95 % bootstrap CI")
    _title(fig, "Every strategy's Sharpe interval contains 1/N's Sharpe (33 of 33)",
           "Research window 2016-01 → 2025-11, walk-forward, net of commission, spread and market impact. Dashed line: "
           "1/N. Formal tests (paired Newey-West, SPA) are in the report.")
    _source(fig, "runlog/phase3/artifacts/real/<universe>/metrics.csv (stationary bootstrap, mean block 21 days)")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.83, bottom=0.14, wspace=0.55)
    return _save(fig, "sharpe_intervals.png")


# ---------------------------------------------------------------------------------------------- 4
def fig_rl_story(plt: Any) -> Path:
    p0 = _json("phase0/artifacts/real/summary.json")
    p3 = _json("phase3/artifacts/real/summary.json")
    p7 = _json("phase7/artifacts/real/summary.json")
    v1 = p0["v1_claims"]
    rows: list[tuple[str, float, str]] = [("v1 claim (look-ahead, overlapping windows)",
                                           v1["rl_ppo"]["sharpe"] - v1["equal_weight"]["sharpe"], "v1")]
    for u, lab in (("nifty", "India"), ("sp500", "US")):
        st = p0["universes"][u]["strategies"]
        rows.append((f"Phase 0 corrected v1 · {lab}", st["rl_ppo"]["sharpe"] - st["equal_weight"]["sharpe"], "fix"))
    for k, lab in (("A", "India"), ("B", "US"), ("C", "global")):
        m = p3["universes"][k]["metrics"]
        rows.append((f"Phase 3 research 2016–25 · {lab}", m["rl_allocator"]["sharpe"] - m["equal_weight"]["sharpe"], "v2"))
    for k, lab in (("A", "India"), ("B", "US"), ("C", "global")):
        m = p7["universes"][k]["metrics"]
        rows.append((f"Phase 7 holdout 2025-26 · {lab}", m["rl_allocator"]["sharpe"] - m["equal_weight"]["sharpe"], "ho"))
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    y = np.arange(len(rows))[::-1]
    for yi, (_lab, val, kind) in zip(y, rows, strict=True):
        col = ORANGE if kind == "v1" else (BLUE if kind == "ho" else GRAY)
        ax.barh(yi, val, height=0.62, color=col, zorder=2)
        ax.text(val + (0.012 if val >= 0 else -0.012), yi, f"{val:+.2f}", va="center",
                ha="left" if val >= 0 else "right", fontsize=8.5, color=INK)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.4, 0.4)
    ax.set_xlabel("RL allocator Sharpe minus 1/N Sharpe")
    _title(fig, "A Sharpe gap of ±0.2 is noise here: v1's error was how its gap was tested",
           "Orange: v1 reported +0.22 with p = 4×10⁻²², counting 735 overlapping days as 3,780 with a look-ahead "
           "reward. Gray: leakage-free re-runs.\nBlue: locked holdout; the US +0.27 has an unadjusted paired p of "
           "0.012 and a Holm-adjusted p of 0.13 across 11 strategies (SPA p 0.12) — not significant.")
    _source(fig, "runlog/phase0, phase3, phase7 artifacts/real/summary.json")
    fig.subplots_adjust(left=0.3, right=0.97, top=0.79, bottom=0.12)
    return _save(fig, "rl_vs_equal_weight.png")


# ---------------------------------------------------------------------------------------------- 5
def fig_quantum(plt: Any) -> Path:
    import matplotlib.colors as mcolors

    d = pd.read_csv(ART / "phase4/artifacts/real/per_instance.csv")
    cap = 10.0  # pfo.quantum.benchmark.GAP_CAP: runs with no feasible sample count as a 1000 % gap
    d["raw"] = d["median_raw_gap"].replace(np.inf, cap).clip(upper=cap)  # no feasible sample = cap (as in Phase 4)
    order = ["sa", "tabu", "sb", "poly_sa_native", "qaoa", "xy_qaoa", "cvar_vqa", "bf_dcqo_open", "random"]
    label = {"sa": "simulated annealing", "tabu": "tabu search", "sb": "simulated bifurcation",
             "poly_sa_native": "polynomial SA (native HUBO)", "qaoa": "QAOA (simulated)",
             "xy_qaoa": "XY-mixer QAOA (simulated)", "cvar_vqa": "CVaR-VQA (simulated)",
             "bf_dcqo_open": "BF-DCQO (simulated)", "random": "random sampling (control)"}
    classes = ["P1", "P2", "P3", "P4"]
    small = d[d["solver"].isin(["qaoa", "cvar_vqa", "bf_dcqo_open"])]["instance"].unique()
    ramp = mcolors.LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    panels = [(d, "All 36 instances (N up to 250)"), (d[d["instance"].isin(small)],
              f"The {len(small)} smallest instances, where every solver ran (≤ 16 qubits)")]
    im = None
    for ax, (dd, ttl) in zip(axes, panels, strict=True):
        raw = dd.groupby(["solver", "problem"])["raw"].median().unstack().reindex(index=order, columns=classes)
        n = dd.groupby(["solver", "problem"])["instance"].nunique().unstack().reindex(index=order, columns=classes)
        vals = np.log10(1 + raw.to_numpy(dtype=float) * 100)
        im = ax.imshow(np.ma.masked_invalid(vals), cmap=ramp, vmin=0, vmax=np.log10(1 + cap * 100), aspect="auto")
        for i in range(len(order)):
            for j in range(len(classes)):
                v = raw.iat[i, j]
                if np.isnan(v):
                    ax.text(j, i, "not run", ha="center", va="center", fontsize=7.5, color=INK_2)
                    continue
                txt = f"≥{cap:.0%}" if v >= cap else f"{v:.0%}" if v >= 0.1 else f"{v:.1%}"
                dark = np.log10(1 + v * 100) > 1.6
                ax.text(j, i - 0.1, txt, ha="center", va="center", fontsize=8.5, fontweight="bold",
                        color="white" if dark else INK)
                ax.text(j, i + 0.28, f"{int(n.iat[i, j])} inst.", ha="center", va="center", fontsize=6.5,
                        color="white" if dark else INK_2)
        for e in range(1, len(order)):
            ax.axhline(e - 0.5, color="white", lw=2)
        for e in range(1, len(classes)):
            ax.axvline(e - 0.5, color="white", lw=2)
        ax.axhline(3.5, color=INK_2, lw=1)
        ax.axhline(7.5, color=INK_2, lw=1)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(["P1\ncardinality", "P2\ninteger lots", "P3\nhigher moments", "P4\nmarket impact"],
                           fontsize=8.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([label[o] for o in order])
        ax.grid(False)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(ttl, loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_ticks([0, 1, 2, 3])
    cb.set_ticklabels(["0 %", "9 %", "99 %", "999 %"])
    cb.outline.set_visible(False)
    cb.set_label("median raw optimality gap (before post-processing)", color=INK_2)
    pp = d.groupby(["solver", "problem"])["median_pp_gap"].median()
    _title(fig, "Quantum benchmark: after classical post-processing every solver, even random sampling, reaches 0 % gap",
           f"Cells: median raw gap to the best known value, 30 seeds per instance ({cap:.0%} = no feasible sample). "
           f"After post-processing the largest median is {pp.max():.1%}.\nRight panel: these instances fit a "
           "simulator, and SCIP proves them optimal in ≤ 4 s, so a low raw gap there is no practical advantage.")
    _source(fig, "runlog/phase4/artifacts/real/per_instance.csv · protocol config/quantum_prereg.json (SHA-256 24e3e187…)")
    fig.subplots_adjust(left=0.165, right=0.88, top=0.8, bottom=0.1, wspace=0.05)
    return _save(fig, "quantum_gaps.png")


# ---------------------------------------------------------------------------------------------- 6
def fig_router(plt: Any) -> Path:
    p5 = {p["policy"]: p for p in _json("phase5/artifacts/real/summary.json")["policies"]["deployed"]}
    p7 = {p["policy"]: p for p in _json("phase7/artifacts/real/summary.json")["router"]["policies"]}
    order = ["race_all", "oracle", "learned_top2", "single_best", "cheapest", "learned", "safety_net_only"]
    label = {"race_all": "race all solvers", "oracle": "oracle (hindsight)", "learned_top2": "learned, top 2",
             "single_best": "single best (tabu)", "cheapest": "cheapest (SA)", "learned": "learned router",
             "safety_net_only": "safety net only"}
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(order))[::-1]
    h = 0.36
    for yi, pol in zip(y, order, strict=True):
        for off, src, col in ((h / 2, p5, GRAY), (-h / 2, p7, BLUE)):
            v = src[pol]["mean_cpu_s"]
            ax.barh(yi + off, v, height=h - 0.04, color=col, zorder=2)
            ax.text(v * 1.08, yi + off, f"{v:.2f} s" if v >= 0.1 else f"{v * 1000:.0f} ms", va="center",
                    fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([label[p] for p in order])
    for lab in ax.get_yticklabels():
        if lab.get_text() == "learned router":
            lab.set_fontweight("bold")
            lab.set_color(INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean CPU seconds per request (log scale)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GRAY), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=[f"Phase 5 held-out instances (n = {p5['learned']['instances']}, 2019–2025)",
                      f"Phase 7 holdout instances (n = {p7['learned']['instances']}, 2025-12 → 2026-11)"],
              loc="lower right")
    ax.set_xlim(0.004, 40)
    _title(fig, "Solver router: race-all quality at ~5 % of the CPU — and the classical safety net alone matches it",
           "Every policy reached 0.000 % median regret, 100 % within 1 % of the best and 0 infeasible outputs on both "
           "test sets,\nso cost is the only difference between them.")
    _source(fig, "runlog/phase5 and phase7 artifacts/real/summary.json · protocol config/router_prereg.json")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.79, bottom=0.13)
    return _save(fig, "router_cost.png")


# ---------------------------------------------------------------------------------------------- 7
def fig_latency(plt: Any) -> Path:
    lt = _json("phase6/artifacts/real/loadtest.json")
    ops = _json("phase6/artifacts/real/operations.json")
    kinds = [("optimize_mv_continuous", "optimise, convex"), ("optimize_discrete_fast", "optimise, discrete (fast)"),
             ("job_status", "job status")]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    y = np.arange(len(kinds))[::-1]
    h = 0.26
    cols = {"p50_ms": GRAY, "p95_ms": "#84b9f3", "p99_ms": BLUE}
    for yi, (k, _lab) in zip(y, kinds, strict=True):
        b = lt["by_kind"][k]
        for i, (q, col) in enumerate(cols.items()):
            v = b[q]
            ax.barh(yi + (1 - i) * h, v, height=h - 0.03, color=col, zorder=2)
            ax.text(v + 2, yi + (1 - i) * h, f"{v:.0f} ms", va="center", fontsize=8, color=INK)
    slo = ops.get("slo", {})
    p99 = float(slo["classical_optimize_p99_ms"])
    ax.axvline(p99, color=ORANGE, lw=1.5, ls=(0, (4, 3)))
    ax.text(p99 - 3, y[0] + 0.48, f"optimise p99 SLO {p99:.0f} ms", ha="right", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([k[1] for k in kinds])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("latency, milliseconds")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in cols.values()], labels=["p50", "p95", "p99"],
              loc="center right", bbox_to_anchor=(0.88, 0.5), ncol=1)
    ax.set_xlim(0, max(p99 * 1.1, 100))
    _title(fig, f"API v2 under open-loop load: {lt['throughput_rps']:.0f} req/s, "
                f"{sum(int(v) for v in lt['codes'].values()):,} requests, {lt['error_rate']:.0%} errors",
           f"Poisson arrivals for {lt['duration_s']} s on a GitHub-hosted Linux runner.\nSLOs: optimise p50 ≤ "
           f"{slo['classical_optimize_p50_ms']} ms and p99 ≤ {slo['classical_optimize_p99_ms']} ms, job status p99 ≤ "
           f"{slo['job_status_p99_ms']} ms, 0 errors — all met.")
    _source(fig, "runlog/phase6/artifacts/real/loadtest.json · SLOs in config/operations.json")
    fig.subplots_adjust(left=0.2, right=0.97, top=0.78, bottom=0.15)
    return _save(fig, "api_latency.png")


def _save(fig: Any, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.savefig(p, dpi=150, metadata={"Software": None, "Creation Time": None})
    import matplotlib.pyplot as plt

    plt.close(fig)
    return p


FIGURES = [fig_equity, fig_research_vs_holdout, fig_sharpe_ci, fig_rl_story, fig_quantum, fig_router, fig_latency]


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    try:
        plt = _style()
    except ImportError:
        print("matplotlib is missing: uv sync --extra docs (or .\\tasks.ps1 install, which includes it)")
        return 1
    for f in FIGURES:
        print("wrote", f(plt).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
