"""Generate experimental datasets, Matplotlib figures (R1-R8, Welch), and JSON summaries.

Reads or generates run-level replication CSVs from ``scenarios.queueing_experiment``,
runs Welch initial-bias checks (S03, S16, S18 at Tw=1000 vs Tw=2000) and the two-stage
tandem M/M/1 -> M/M/1 network experiment, and saves publication-grade 300 DPI figures
plus a single machine-verified JSON bundle for the Final Report.

Usage:
    python -B -m scenarios.report_artifacts
    python -B -m scenarios.report_artifacts --runs-csv results/experiment_runs.csv --fig-dir Spe-Ass-Spec-CC001/graphics
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from bkitevsim.metrics import (
    METRIC_NAMES,
    QueueScenario,
    SCENARIOS,
    SCENARIOS_BY_ID,
    confidence_intervals,
    summarize_replications,
    theoretical_metrics,
)
from scenarios.queueing_experiment import (
    _write_csv,
    run_precision_experiments,
    run_replication,
    run_welch_trace,
)
from scenarios.tandem_queue_network import run_tandem_experiment

MODEL_STYLES: Dict[str, Dict[str, Any]] = {
    "M/M/1": {"color": "#1f77b4", "marker": "o", "linestyle": "-"},
    "M/M/1/K": {"color": "#ff7f0e", "marker": "s", "linestyle": "--"},
    "M/M/inf": {"color": "#2ca02c", "marker": "^", "linestyle": "-."},
    "M/M/n/n": {"color": "#d62728", "marker": "D", "linestyle": ":"},
    "M/M/c": {"color": "#9467bd", "marker": "v", "linestyle": "-"},
    "M/M/c/K": {"color": "#8c564b", "marker": "P", "linestyle": "--"},
}


def _parse_float(value: Any) -> Optional[float]:
    if value in (None, "", "None"):
        return None
    return float(value)


def _parse_int(value: Any) -> Optional[int]:
    if value in (None, "", "None"):
        return None
    return int(float(value))


def load_runs_csv(path: Path) -> List[Dict[str, Any]]:
    """Load run-level replication rows from CSV with typed numeric columns."""
    rows: List[Dict[str, Any]] = []
    int_fields = {
        "servers", "capacity", "seed", "events_processed",
        "offered", "admitted", "blocked", "departures",
        "cohort_completed", "cohort_pending",
    }
    str_fields = {"scenario_id", "model"}
    with path.open("r", newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            parsed: Dict[str, Any] = {}
            for key, val in raw.items():
                if key in str_fields:
                    parsed[key] = val
                elif key in int_fields:
                    parsed[key] = _parse_int(val)
                else:
                    parsed[key] = _parse_float(val)
            rows.append(parsed)
    return rows


def run_welch_bias_validation(
    scenario_ids: Sequence[str] = ("S03", "S16", "S18"),
    replications: int = 10,
    observation: float = 10_000.0,
    base_seed: int = 263_000,
) -> Dict[str, Any]:
    """Run Welch graphical traces and Tw=1000 vs Tw=2000 comparison for heavy stable scenarios."""
    traces: Dict[str, Any] = {}
    comparisons: List[Dict[str, Any]] = []
    for idx, sid in enumerate(scenario_ids):
        scenario = SCENARIOS_BY_ID[sid]
        trace_seeds = [base_seed + idx * 10_000 + r for r in range(replications)]
        traces[sid] = run_welch_trace(
            scenario, seeds=trace_seeds, horizon=4_000.0, bin_width=50.0, moving_window=5
        )
        rows_1000 = [
            run_replication(scenario, seed=base_seed + idx * 10_000 + 100 + r, warmup=1_000.0, observation=observation)
            for r in range(replications)
        ]
        rows_2000 = [
            run_replication(scenario, seed=base_seed + idx * 10_000 + 200 + r, warmup=2_000.0, observation=observation)
            for r in range(replications)
        ]
        ci1_map = confidence_intervals({m: [row[m] for row in rows_1000] for m in ("Wq", "L")})
        ci2_map = confidence_intervals({m: [row[m] for row in rows_2000] for m in ("Wq", "L")})
        for metric in ("Wq", "L"):
            r1 = ci1_map[metric]
            r2 = ci2_map[metric]
            ci1 = {
                "mean": r1["mean"],
                "ci_low": r1["low"],
                "ci_high": r1["high"],
                "half_width": (r1["high"] - r1["low"]) / 2.0
                if r1["low"] is not None and r1["high"] is not None
                else None,
            }
            ci2 = {
                "mean": r2["mean"],
                "ci_low": r2["low"],
                "ci_high": r2["high"],
                "half_width": (r2["high"] - r2["low"]) / 2.0
                if r2["low"] is not None and r2["high"] is not None
                else None,
            }
            overlap = (
                ci1["ci_low"] is not None
                and ci2["ci_low"] is not None
                and max(ci1["ci_low"], ci2["ci_low"]) <= min(ci1["ci_high"], ci2["ci_high"])
            )
            comparisons.append(
                {
                    "scenario_id": sid,
                    "model": scenario.model,
                    "metric": metric,
                    "replications": replications,
                    "theory": theoretical_metrics(scenario)[metric],
                    "tw1000": ci1,
                    "tw2000": ci2,
                    "intervals_overlap": overlap,
                }
            )
    return {"traces": traces, "comparisons": comparisons}


def generate_figures(
    summary_rows: List[Dict[str, Any]],
    welch_traces: Dict[str, Any],
    fig_dir: Path,
) -> List[Path]:
    """Generate all 8 planned figures (R1-R8) plus the Welch initial-bias figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 300,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )

    fig_dir.mkdir(parents=True, exist_ok=True)
    by_id = {row["scenario_id"]: row for row in summary_rows}
    saved: List[Path] = []

    # ---- R1: Wq vs rho (log y) for M/M/1, M/M/2, M/M/4 ----
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    rhos_curve = np.linspace(0.25, 0.92, 200)
    r1_groups = [
        ("M/M/1 (c=1)", 1, ["S01", "S02", "S03"], "#1f77b4", "o", "-"),
        ("M/M/2 (c=2)", 2, ["S15", "S16"], "#9467bd", "v", "--"),
        ("M/M/4 (c=4)", 4, ["S17", "S18"], "#2ca02c", "^", "-."),
    ]
    for label, c_val, sids, color, marker, ls in r1_groups:
        wq_th = [
            theoretical_metrics(
                QueueScenario(
                    "T",
                    "M/M/1" if c_val == 1 else "M/M/c",
                    float(rho * c_val),
                    1.0,
                    c_val,
                    None,
                    float(rho),
                )
            )["Wq"]
            for rho in rhos_curve
        ]
        ax.plot(rhos_curve, wq_th, color=color, linestyle=ls, linewidth=1.6, label=f"{label} theory")
        xs = [by_id[s]["load"] for s in sids]
        ys = [by_id[s]["Wq_mean"] for s in sids]
        yerr = [by_id[s]["Wq_ci_half_width"] or 0.0 for s in sids]
        ax.errorbar(
            xs, ys, yerr=yerr, fmt=marker, color=color, markersize=6,
            capsize=4, elinewidth=1.3, linestyle="none", label=f"{label} sim (95% CI)",
        )
    ax.set_yscale("log")
    ax.set_xlabel(r"Nominal offered load $\rho = \lambda / (c\mu)$")
    ax.set_ylabel(r"Mean waiting time $W_q$ (time units, log scale)")
    ax.set_title(r"R1: Waiting Time $W_q$ vs. Offered Load $\rho$ (Unbounded Queues, $\mu = 1$)")
    ax.legend(ncol=2, loc="upper left", frameon=True)
    fig.tight_layout()
    p = fig_dir / "fig_R1_wq_vs_rho.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    # ---- R2: Measured utilization U vs offered load rho ----
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    rho_ref = np.linspace(0.2, 1.25, 100)
    ax.plot(rho_ref, np.minimum(rho_ref, 1.0), color="black", linestyle=":", linewidth=1.4, label=r"$\min(\rho, 1)$ bound")
    ax.plot(rho_ref, rho_ref, color="gray", linestyle="--", linewidth=1.0, alpha=0.7, label=r"$U = \rho$")
    for model in ("M/M/1", "M/M/1/K", "M/M/n/n", "M/M/c", "M/M/c/K"):
        m_rows = [r for r in summary_rows if r["model"] == model]
        st = MODEL_STYLES[model]
        xs = [
            r["arrival_rate"] / (r["servers"] * r["service_rate"])
            for r in m_rows
        ]
        ys = [r["U_mean"] for r in m_rows]
        yerr = [r["U_ci_half_width"] or 0.0 for r in m_rows]
        ax.errorbar(
            xs, ys, yerr=yerr, fmt=st["marker"], color=st["color"], markersize=6,
            capsize=3, elinewidth=1.2, linestyle="none", label=model,
        )
    ax.set_xlim(0.2, 1.6)
    ax.set_ylim(0.2, 1.08)
    ax.set_xlabel(r"Normalized offered load $\rho = \lambda / (c\mu)$")
    ax.set_ylabel(r"Measured server utilization $U$")
    ax.set_title(r"R2: Measured Utilization $U$ vs. Offered Load $\rho$ (All Finite-Server Scenarios)")
    ax.legend(loc="lower right", ncol=2, frameon=True)
    fig.tight_layout()
    p = fig_dir / "fig_R2_u_vs_rho.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    # ---- R3: Throughput X vs c (grouped bars at rho=0.6 and rho=0.9) ----
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    c_labels = ["c = 1", "c = 2", "c = 4"]
    x_pos = np.arange(len(c_labels))
    width = 0.34
    sids_06 = ["S02", "S15", "S17"]
    sids_09 = ["S03", "S16", "S18"]
    y06 = [by_id[s]["X_mean"] for s in sids_06]
    e06 = [by_id[s]["X_ci_half_width"] or 0.0 for s in sids_06]
    t06 = [by_id[s]["X_theory"] for s in sids_06]
    y09 = [by_id[s]["X_mean"] for s in sids_09]
    e09 = [by_id[s]["X_ci_half_width"] or 0.0 for s in sids_09]
    t09 = [by_id[s]["X_theory"] for s in sids_09]
    ax.bar(x_pos - width / 2, y06, width, yerr=e06, capsize=4, color="#1f77b4", hatch="//", edgecolor="black", label=r"$\rho = 0.6$ simulated (95% CI)")
    ax.bar(x_pos + width / 2, y09, width, yerr=e09, capsize=4, color="#ff7f0e", hatch="\\\\", edgecolor="black", label=r"$\rho = 0.9$ simulated (95% CI)")
    ax.scatter(x_pos - width / 2, t06, facecolors="white", edgecolors="black", s=55, zorder=5, label=r"Theoretical $X = \rho c \mu$")
    ax.scatter(x_pos + width / 2, t09, facecolors="white", edgecolors="black", s=55, zorder=5)
    for xp, val in zip(x_pos - width / 2, y06):
        ax.text(xp, val + 0.09, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    for xp, val in zip(x_pos + width / 2, y09):
        ax.text(xp, val + 0.09, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(c_labels)
    ax.set_ylabel(r"Throughput $X$ (jobs/time unit)")
    ax.set_ylim(0, 4.2)
    ax.set_title(r"R3: Throughput $X$ vs. Server Count $c$ at $\rho \in \{0.6, 0.9\}$ ($\mu = 1$)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p = fig_dir / "fig_R3_x_vs_c.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    # ---- R4: M/M/infinity Mean busy servers vs offered traffic a ----
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    a_line = np.linspace(0.0, 4.4, 100)
    ax.plot(a_line, a_line, color="black", linestyle="-", linewidth=1.5, label=r"Theoretical $L = a = \lambda / \mu$")
    sids_inf = ["S08", "S09", "S10"]
    xs = [by_id[s]["load"] for s in sids_inf]
    ys = [by_id[s]["mean_busy_servers_mean"] for s in sids_inf]
    yerr = [by_id[s]["mean_busy_servers_ci_half_width"] or 0.0 for s in sids_inf]
    ax.errorbar(
        xs, ys, yerr=yerr, fmt="^", color="#2ca02c", markersize=7,
        capsize=4, elinewidth=1.4, linestyle="none", label=r"M/M/$\infty$ simulated (95% CI)",
    )
    r4_offsets = {"S08": (8, -12), "S09": (8, -12), "S10": (-72, 6)}
    for sid, x, y in zip(sids_inf, xs, ys):
        ax.annotate(
            f"{sid} ({y:.3f})",
            (x, y),
            xytext=r4_offsets.get(sid, (8, -12)),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax.set_xlabel(r"Offered traffic intensity $a = \lambda / \mu$ (Erlangs)")
    ax.set_ylabel("Mean busy servers")
    ax.set_title(r"R4: M/M/$\infty$ Mean Busy Servers vs. Offered Traffic $a$ (S08–S10)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p = fig_dir / "fig_R4_mminf_busy_vs_a.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    # ---- R5: Pblock vs rho (log y) for M/M/1/K and M/M/c/K ----
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    r5_series = [
        ("M/M/1/K (c=1, K=5)", ["S04", "S05"], "#ff7f0e", "s", "-"),
        ("M/M/1/K (c=1, K=20)", ["S06", "S07"], "#d62728", "D", "--"),
        ("M/M/c/K (c=2, K=4, B=2)", ["S19", "S20"], "#1f77b4", "o", "-"),
        ("M/M/c/K (c=2, K=12, B=10)", ["S21", "S22"], "#2ca02c", "^", "--"),
        ("M/M/c/K (c=4, K=6, B=2)", ["S23", "S24"], "#9467bd", "v", "-."),
        ("M/M/c/K (c=4, K=14, B=10)", ["S25", "S26"], "#8c564b", "P", ":"),
    ]
    floor = 1e-6
    for label, sids, color, marker, ls in r5_series:
        xs = [by_id[s]["load"] for s in sids]
        ys = [max(by_id[s]["Pblock_mean"] or 0.0, floor) for s in sids]
        yerr_hi = [by_id[s]["Pblock_ci_half_width"] or 0.0 for s in sids]
        yerr_lo = [min(y - floor * 0.5, e) for y, e in zip(ys, yerr_hi)]
        ths = [max(by_id[s]["Pblock_theory"] or 0.0, floor) for s in sids]
        ax.plot(xs, ths, color=color, linestyle=ls, linewidth=1.3, alpha=0.8)
        ax.errorbar(
            xs, ys, yerr=[yerr_lo, yerr_hi], fmt=marker, color=color, markersize=6,
            capsize=3.5, elinewidth=1.2, linestyle="none", label=label,
        )
    ax.set_yscale("log")
    ax.set_xlim(0.5, 1.3)
    ax.set_ylim(6e-7, 0.6)
    if (by_id["S06"]["Pblock_mean"] or 0.0) == 0.0:
        ax.annotate(
            "S06: sim=0\n(floor 1e-6)",
            (0.6, floor),
            xytext=(12, 6),
            textcoords="offset points",
            fontsize=7.8,
            color="#d62728",
        )
    ax.set_xticks([0.6, 1.2])
    ax.set_xlabel(r"Nominal offered load $\rho = \lambda / (c\mu)$")
    ax.set_ylabel(r"Blocking probability $P_{\mathrm{block}}$ (log scale)")
    ax.set_title(r"R5: Blocking Probability $P_{\mathrm{block}}$ vs. $\rho$ for Finite-Capacity Queues")
    ax.legend(loc="lower right", ncol=2, frameon=True, fontsize=8)
    fig.tight_layout()
    p = fig_dir / "fig_R5_pblock_vs_rho.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    # ---- R6: M/M/n/n Pblock vs a over Erlang-B curves ----
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    a_grid = np.linspace(0.2, 3.6, 200)
    for n_val, sids, color, marker, ls in [
        (2, ["S11", "S12"], "#d62728", "D", "-"),
        (4, ["S13", "S14"], "#1f77b4", "o", "--"),
    ]:
        pb_th = [
            theoretical_metrics(
                QueueScenario("T", "M/M/n/n", float(a_val), 1.0, n_val, n_val, float(a_val))
            )["Pblock"]
            for a_val in a_grid
        ]
        ax.plot(a_grid, pb_th, color=color, linestyle=ls, linewidth=1.6, label=f"Erlang-B theory (n={n_val})")
        xs = [by_id[s]["load"] for s in sids]
        ys = [by_id[s]["Pblock_mean"] for s in sids]
        yerr = [by_id[s]["Pblock_ci_half_width"] or 0.0 for s in sids]
        ax.errorbar(
            xs, ys, yerr=yerr, fmt=marker, color=color, markersize=6.5,
            capsize=4, elinewidth=1.3, linestyle="none", label=f"Simulated n={n_val} (95% CI)",
        )
    ax.set_xlabel(r"Offered traffic intensity $a = \lambda / \mu$ (Erlangs)")
    ax.set_ylabel(r"Blocking probability $P_{\mathrm{block}}$")
    ax.set_title(r"R6: M/M/$n$/$n$ Blocking Probability vs. Erlang-B Theory (S11–S14)")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    p = fig_dir / "fig_R6_mmnn_erlang_b.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    # ---- R7: Wq vs Pblock (loss-delay trade-off for finite-capacity queues) ----
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    finite_ids = ["S04", "S05", "S06", "S07", "S19", "S20", "S21", "S22", "S23", "S24", "S25", "S26"]
    label_offsets = {
        "S06": (4, 18), "S04": (16, 14), "S21": (10, 0), "S25": (10, -10),
        "S23": (10, -16), "S19": (12, 8),
        "S05": (-52, 8), "S07": (8, -6),
        "S20": (-30, -16), "S22": (8, 4), "S24": (-34, 10), "S26": (8, 4),
    }
    leader_ids = {"S04", "S06", "S23", "S25", "S19", "S20", "S24"}
    for model in ("M/M/1/K", "M/M/c/K"):
        st = MODEL_STYLES[model]
        m_sids = [s for s in finite_ids if by_id[s]["model"] == model]
        xs = [by_id[s]["Pblock_mean"] for s in m_sids]
        ys = [by_id[s]["Wq_mean"] for s in m_sids]
        ax.scatter(xs, ys, color=st["color"], marker=st["marker"], s=58, label=model, zorder=4)
        for s, x, y in zip(m_sids, xs, ys):
            k_val = by_id[s]["capacity"]
            dx, dy = label_offsets.get(s, (6, 4))
            arrow = {"arrowstyle": "-", "color": "#777777", "lw": 0.6} if s in leader_ids else None
            ax.annotate(
                f"{s} (K={k_val})",
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.6,
                arrowprops=arrow,
            )
    ax.set_xlim(-0.015, 0.318)
    ax.set_ylim(-1.7, 15.6)
    ax.set_xlabel(r"Blocking probability $P_{\mathrm{block}}$")
    ax.set_ylabel(r"Mean waiting time $W_q$ (time units)")
    ax.set_title(r"R7: Loss-Delay Trade-Off ($W_q$ vs. $P_{\mathrm{block}}$) Across Finite-Capacity Scenarios")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    p = fig_dir / "fig_R7_wq_vs_pblock.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    # ---- R8: Simulated vs Theoretical Mean (all comparable positive metrics) ----
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    vals_min, vals_max = 1e-4, 25.0
    diag = np.logspace(math.log10(vals_min), math.log10(vals_max), 200)
    ax.plot(diag, diag, color="black", linestyle="-", linewidth=1.3, label="Identity $y = x$")
    ax.fill_between(diag, diag * 0.95, diag * 1.05, color="gray", alpha=0.18, label=r"$\pm 5\%$ target band")
    for model, st in MODEL_STYLES.items():
        txs: List[float] = []
        sxs: List[float] = []
        for r in summary_rows:
            if r["model"] != model:
                continue
            for m in METRIC_NAMES:
                tv = r.get(f"{m}_theory")
                sv = r.get(f"{m}_mean")
                if tv is not None and sv is not None and tv >= 1e-4 and sv >= 1e-4:
                    txs.append(tv)
                    sxs.append(sv)
        if txs:
            ax.scatter(txs, sxs, color=st["color"], marker=st["marker"], s=34, alpha=0.85, label=model, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(vals_min, vals_max)
    ax.set_ylim(vals_min, vals_max)
    ax.set_xlabel("Theoretical steady-state value (log scale)")
    ax.set_ylabel("Simulated replication mean (log scale)")
    ax.set_title("R8: Overall Validation — Simulated vs. Theoretical Means (26 Scenarios)")
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=8)
    fig.tight_layout()
    p = fig_dir / "fig_R8_sim_vs_theory.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    # ---- Welch Initial-Bias Plot (S03, S16, S18) ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharex=True)
    for ax_i, sid in zip(axes, ("S03", "S16", "S18")):
        tr = welch_traces[sid]
        xs = tr["bin_centers"]
        ax_i.plot(xs, tr["raw_mean_N"], color="#aec7e8", linewidth=1.0, label="Raw bin mean")
        ax_i.plot(xs, tr["welch_smoothed_N"], color="#1f77b4", linewidth=1.8, label="Welch MA (w=5)")
        ax_i.axhline(tr["theory_L"], color="#d62728", linestyle="--", linewidth=1.2, label="Theoretical $L$")
        ax_i.axvline(1000.0, color="#2ca02c", linestyle=":", linewidth=1.3, label=r"$T_w=1000$")
        ax_i.axvline(2000.0, color="#9467bd", linestyle="-.", linewidth=1.1, label=r"$T_w=2000$")
        c_tag = f"M/M/{SCENARIOS_BY_ID[sid].servers}"
        ax_i.set_title(f"{sid} ({c_tag}, $\\rho=0.9$, $L={tr['theory_L']:.2f}$)")
        ax_i.set_xlabel("Simulation time $t$")
    axes[0].set_ylabel(r"Mean jobs in system $N(t)$")
    axes[0].legend(loc="lower right", fontsize=7.2, frameon=True)
    fig.suptitle(r"Welch Graphical Initial-Bias Procedure for Heavy Stable Scenarios ($R = 10$ pilot runs)")
    fig.tight_layout()
    p = fig_dir / "fig_welch_bias.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    saved.append(p)

    return saved


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-csv", type=Path, default=Path("results/experiment_runs.csv"))
    parser.add_argument("--fig-dir", type=Path, default=Path("Spe-Ass-Spec-CC001/graphics"))
    parser.add_argument("--bundle-out", type=Path, default=Path("results/report_bundle.json"))
    parser.add_argument("--replications", type=int, default=10)
    parser.add_argument("--adaptive-target", type=float, default=0.10)
    parser.add_argument("--max-replications", type=int, default=30)
    parser.add_argument("--warmup", type=float, default=1_000.0)
    parser.add_argument("--observation", type=float, default=10_000.0)
    parser.add_argument("--seed", type=int, default=261_000)
    parser.add_argument("--reuse-csv", action="store_true", help="Reuse existing runs CSV if present")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)

    precision_audit: List[Dict[str, Any]] = []
    if args.reuse_csv and args.runs_csv.exists():
        rows = load_runs_csv(args.runs_csv)
        if args.bundle_out.exists():
            prior_bundle = json.loads(args.bundle_out.read_text(encoding="utf-8"))
            precision_audit = prior_bundle.get("precision_audit", [])
    else:
        rows, precision_audit = run_precision_experiments(
            SCENARIOS,
            initial_replications=args.replications,
            warmup=args.warmup,
            observation=args.observation,
            base_seed=args.seed,
            target_rel_half_width=args.adaptive_target,
            max_replications=args.max_replications,
            quiet=False,
        )
        _write_csv(args.runs_csv, rows)

    summary = summarize_replications(rows)
    summary_csv = args.runs_csv.with_name(f"{args.runs_csv.stem}_summary.csv")
    _write_csv(summary_csv, summary)

    welch = run_welch_bias_validation(replications=10, observation=args.observation)
    tandem = run_tandem_experiment(
        arrival_rate=0.6, mu1=1.0, mu2=1.2, replications=20,
        warmup=args.warmup, observation=args.observation,
    )
    saved_figs = generate_figures(summary, welch["traces"], args.fig_dir)

    bundle = {
        "total_runs": len(rows),
        "precision_audit": precision_audit,
        "summary": summary,
        "welch_comparisons": welch["comparisons"],
        "tandem": {
            "config": tandem["config"],
            "theory": tandem["theory"],
            "summary": tandem["summary"],
        },
        "figures": [str(p) for p in saved_figs],
    }
    args.bundle_out.parent.mkdir(parents=True, exist_ok=True)
    args.bundle_out.write_text(json.dumps(bundle, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Generated {len(saved_figs)} figures in {args.fig_dir} and bundle at {args.bundle_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
