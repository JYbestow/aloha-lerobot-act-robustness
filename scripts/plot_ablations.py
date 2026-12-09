"""Generate publication-grade ablation and failure-analysis figures for ACT experiments.

Reads verified results.json files directly from D:\\embodied_proj\\outputs\\ and writes
300-DPI PNG figures to:
  1. D:\\embodied_proj\\aloha-lerobot-act-robustness\\figures\\
  2. d:\\document\\已用\\2026冬\\具身智能\\figures\\
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

OUTPUTS_ROOT = Path(r"D:\embodied_proj\outputs")
REPO_FIG_DIR = Path(r"D:\embodied_proj\aloha-lerobot-act-robustness\figures")
DOC_FIG_DIR = Path(r"d:\document\已用\2026冬\具身智能\figures")

# Okabe-Ito / Nature-inspired colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6B7280"
C_DARK = "#1F2937"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "legend.edgecolor": "#D1D5DB",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def load_all_results() -> dict[str, dict[str, dict]]:
    exp_dirs = [
        "day2_eval_baseline_10k",
        "day3_eval_baseline_10k_rhc20",
        "day2_eval_baseline_10k_te",
        "day3_eval_chunk50_10k",
        "day3_eval_chunk10_10k",
        "day3_eval_data25_10k",
        "day3_eval_data10_10k",
        "day2_eval_enhanced_dr_10k",
        "day2_eval_enhanced_v2_photo_10k",
        "day2_eval_enhanced_v2_photo_10k_te",
        "day4_bench_act_openloop_hz",
        "day4_bench_act_rhc20_hz",
        "day4_bench_act_te_hz",
        "day4_eval_act_photo_openloop",
        "day4_eval_act_photo_rhc20",
        "day4_eval_diffusion_10k_ddim16",
        "day4_eval_diffusion_20k_ddim16",
        "day4_eval_diffusion_20k_ddpm100",
    ]
    all_data: dict[str, dict[str, dict]] = {}
    for d in exp_dirs:
        p = OUTPUTS_ROOT / d / "results.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing required results file: {p}")
        with p.open("r", encoding="utf-8") as f:
            rows = json.load(f)
        all_data[d] = {row["condition"]: row for row in rows}
    return all_data


def save_and_mirror(fig: plt.Figure, filename: str) -> Path:
    REPO_FIG_DIR.mkdir(parents=True, exist_ok=True)
    DOC_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_repo = REPO_FIG_DIR / filename
    out_doc = DOC_FIG_DIR / filename
    fig.savefig(out_repo, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    shutil.copy2(out_repo, out_doc)
    print(f"Saved: {out_repo}  ->  mirrored to {out_doc}")
    return out_repo


def plot_fig1_mechanism_ablations(data: dict[str, dict[str, dict]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    fig.subplots_adjust(wspace=0.36)

    # ------------------------------------------------------------------
    # Panel (a): Action Chunk Size Ablation
    # ------------------------------------------------------------------
    ax = axes[0]
    exps_a = [
        ("10", "day3_eval_chunk10_10k"),
        ("50", "day3_eval_chunk50_10k"),
        ("100", "day2_eval_baseline_10k"),
    ]
    x = np.arange(len(exps_a))
    w = 0.34
    id_sr = [data[k]["id"]["success_rate"] for _, k in exps_a]
    ood_sr = [data[k]["ood_pos"]["success_rate"] for _, k in exps_a]
    id_d2 = [data[k]["id"]["avg_smoothness_d2"] for _, k in exps_a]

    b1 = ax.bar(x - w / 2, id_sr, width=w, color=C_BLUE, label="Standard ID (%)", zorder=3)
    b2 = ax.bar(x + w / 2, ood_sr, width=w, color=C_SKY, label="OOD-Pos (%)", zorder=3)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2.0,
            f"{h:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=C_DARK,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in exps_a])
    ax.set_xlabel("Action Chunk Size (k = n_action_steps)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3, linestyle="--", zorder=0)
    ax.spines["top"].set_visible(False)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_color(C_VERMILION)
    ln = ax_r.plot(
        x,
        [v * 1e3 for v in id_d2],
        color=C_VERMILION,
        marker="D",
        markersize=6.5,
        linewidth=1.9,
        linestyle="--",
        label=r"ID Jitter $d_2$ ($\times 10^{-3}$)",
        zorder=5,
    )
    ax_r.set_ylabel(r"Action Jitter $d_2$ ($\times 10^{-3}$, lower=better)", color=C_VERMILION)
    ax_r.tick_params(axis="y", colors=C_VERMILION)
    ax_r.set_ylim(0, 7.2)

    # Annotate d2 values carefully away from bars
    d2_offsets = [(0.16, 0.32), (0.0, -0.52), (0.0, 0.42)]
    for xi, val, (dx, dy) in zip(x, [v * 1e3 for v in id_d2], d2_offsets):
        ax_r.text(
            xi + dx,
            val + dy,
            f"{val:.2f}",
            color=C_VERMILION,
            fontsize=8.3,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.8),
        )

    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(handles1 + handles2, labels1 + labels2, loc="upper left", fontsize=8.0)
    ax.set_title("(a) Action Chunk Size Ablation (N=50)")

    # ------------------------------------------------------------------
    # Panel (b): Inference Strategy on Baseline 10K
    # ------------------------------------------------------------------
    ax = axes[1]
    exps_b = [
        ("Open-Loop\n(k=100)", "day2_eval_baseline_10k"),
        ("RHC\n(k=20)", "day3_eval_baseline_10k_rhc20"),
        ("Temporal Ens.\n(m=0.01)", "day2_eval_baseline_10k_te"),
    ]
    xb = np.arange(len(exps_b))
    id_sr_b = [data[k]["id"]["success_rate"] for _, k in exps_b]
    ood_sr_b = [data[k]["ood_pos"]["success_rate"] for _, k in exps_b]
    id_d2_b = [data[k]["id"]["avg_smoothness_d2"] for _, k in exps_b]

    b1 = ax.bar(xb - w / 2, id_sr_b, width=w, color=C_BLUE, label="Standard ID (%)", zorder=3)
    b2 = ax.bar(xb + w / 2, ood_sr_b, width=w, color=C_SKY, label="OOD-Pos (%)", zorder=3)

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2.0,
            f"{h:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=C_DARK,
        )

    # Smoothness badges above each strategy
    d2_labels = [
        f"d2 = {id_d2_b[0]:.2e}",
        f"d2 = {id_d2_b[1]:.2e}",
        f"d2 = {id_d2_b[2]:.1e}\n(26x smoother)",
    ]
    badge_y = [81.0, 106.0, 91.5]
    for xi, txt, by in zip(xb, d2_labels, badge_y):
        is_te = xi == 2
        ax.text(
            xi,
            by,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold" if is_te else "normal",
            color=C_GREEN if is_te else C_GRAY,
            bbox=dict(
                boxstyle="round,pad=0.22",
                fc="#ECFDF5" if is_te else "#F3F4F6",
                ec=C_GREEN if is_te else "#D1D5DB",
                lw=0.8,
            ),
        )

    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for lbl, _ in exps_b])
    ax.set_xlabel("Inference Control Mode (Same 10K Weights)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 130)
    ax.grid(axis="y", alpha=0.3, linestyle="--", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, fontsize=7.8)
    ax.set_title("(b) Inference Strategy on Baseline 10K")

    # ------------------------------------------------------------------
    # Panel (c): Data Scaling Law (Fixed 10K Steps, ID)
    # ------------------------------------------------------------------
    ax = axes[2]
    exps_c = [
        ("10", "day3_eval_data10_10k"),
        ("25", "day3_eval_data25_10k"),
        ("50", "day2_eval_baseline_10k"),
    ]
    xc = np.arange(len(exps_c))
    sr_c = [data[k]["id"]["success_rate"] for _, k in exps_c]
    rew_c = [data[k]["id"]["avg_max_reward"] for _, k in exps_c]

    bc = ax.bar(xc, sr_c, width=0.46, color=C_GREEN, alpha=0.88, label="ID Success Rate (%)", zorder=3)
    for bar in bc:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 2.2,
            f"{h:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=C_DARK,
        )

    ax.set_xticks(xc)
    ax.set_xticklabels([f"{lbl} demos" for lbl, _ in exps_c])
    ax.set_xlabel("Training Demonstrations (Fixed 10K Steps)")
    ax.set_ylabel("ID Success Rate (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3, linestyle="--", zorder=0)
    ax.spines["top"].set_visible(False)

    ax_rc = ax.twinx()
    ax_rc.spines["top"].set_visible(False)
    ax_rc.spines["right"].set_color(C_ORANGE)
    ax_rc.plot(
        xc,
        rew_c,
        color=C_ORANGE,
        marker="o",
        markersize=7,
        linewidth=2.1,
        label="Avg Max Reward (0-4)",
        zorder=5,
    )
    ax_rc.set_ylabel("Avg Max Reward (max = 4.0)", color=C_ORANGE)
    ax_rc.tick_params(axis="y", colors=C_ORANGE)
    ax_rc.set_ylim(0, 5.6)

    for xi, rv in zip(xc, rew_c):
        ax_rc.text(
            xi,
            rv - 0.38,
            f"{rv:.2f}",
            color="#B45309",
            fontsize=8.3,
            fontweight="bold",
            ha="center",
            va="top",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_ORANGE, lw=0.7, alpha=0.92),
            zorder=6,
        )

    ax.annotate(
        "2x epochs/demo at N=25\nsaturates scripted ID",
        xy=(1, 87),
        xytext=(1.15, 99),
        fontsize=7.8,
        color=C_DARK,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFBEB", ec=C_ORANGE, lw=0.8),
    )

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_rc.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.0)
    ax.set_title("(c) Data Scaling (Scripted, Open-Loop)")

    fig.suptitle(
        "ACT Core Mechanism & Data-Scale Ablations on AlohaTransferCube-v0 (n=20 eps/cond, 10K Steps)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    save_and_mirror(fig, "fig1_act_mechanism_ablations.png")


def plot_fig2_ood_robustness_matrix(data: dict[str, dict[str, dict]]) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.4))

    conditions = [
        ("id", "Standard ID"),
        ("ood_pos", "OOD Position"),
        ("visual_perturb", "Visual Perturb"),
        ("physics_perturb", "Physics Perturb"),
    ]
    models = [
        ("Baseline (Open-Loop, k=100)", "day2_eval_baseline_10k", C_BLUE),
        ("Baseline (RHC, k=20)", "day3_eval_baseline_10k_rhc20", C_GREEN),
        ("Enhanced v1 (DR + Affine)", "day2_eval_enhanced_dr_10k", C_ORANGE),
        ("Enhanced v2 (DR + Photo Only)", "day2_eval_enhanced_v2_photo_10k", C_VERMILION),
    ]

    x = np.arange(len(conditions))
    n_m = len(models)
    w = 0.19
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * w

    for idx, (label, key, color) in enumerate(models):
        vals = [data[key][c]["success_rate"] for c, _ in conditions]
        bars = ax.bar(x + offsets[idx], vals, width=w, color=color, label=label, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.6,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=C_DARK,
            )

    # Diagnostic callouts
    ax.annotate(
        "RHC-20: +25% on ID,\nbut 50% -> 0% on Visual OOD\n(amplifies unaugmented visual error)",
        xy=(2 + offsets[1], 4),
        xytext=(1.75, 68),
        fontsize=8.2,
        color=C_DARK,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=C_GREEN, lw=0.9),
    )

    ax.annotate(
        "DR lifts heavy/slippery cubes\n(R>=2: 12/20 v1, 6/20 v2 vs 0/20 Base)\nbut 50 sparse demos underfit handover",
        xy=(3 + offsets[2], 16.5),
        xytext=(2.92, 44),
        fontsize=8.0,
        color=C_DARK,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=C_ORANGE, lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conditions], fontsize=10, fontweight="bold")
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3, linestyle="--", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=4,
        fontsize=8.8,
        frameon=True,
    )
    ax.set_title(
        "4-Condition OOD Generalization Matrix on AlohaTransferCube-v0",
        pad=46,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.02,
        "Note: n = 20 randomized episodes per condition; all models trained for a fixed budget of 10,000 gradient steps (batch_size=8).",
        ha="center",
        fontsize=8.5,
        color=C_GRAY,
    )
    save_and_mirror(fig, "fig2_ood_robustness_matrix.png")


def plot_fig3_failure_stage_breakdown(data: dict[str, dict[str, dict]]) -> None:
    rows_spec = [
        # Block 1: Baseline & Inference
        ("Baseline RHC-20 (ID)", "day3_eval_baseline_10k_rhc20", "id"),
        ("Baseline TE m=0.01 (ID)", "day2_eval_baseline_10k_te", "id"),
        ("Baseline Open-Loop (ID)", "day2_eval_baseline_10k", "id"),
        ("Baseline Open-Loop (Visual)", "day2_eval_baseline_10k", "visual_perturb"),
        ("Baseline RHC-20 (Visual)", "day3_eval_baseline_10k_rhc20", "visual_perturb"),
        ("Baseline Open-Loop (OOD-Pos)", "day2_eval_baseline_10k", "ood_pos"),
        ("Baseline Open-Loop (Physics)", "day2_eval_baseline_10k", "physics_perturb"),
        # Block 2: Chunk & Data Ablation
        ("Chunk-50 Open-Loop (ID)", "day3_eval_chunk50_10k", "id"),
        ("Chunk-10 Open-Loop (ID)", "day3_eval_chunk10_10k", "id"),
        ("Data-10 Open-Loop (ID)", "day3_eval_data10_10k", "id"),
        # Block 3: DR Models on Physics
        ("Enhanced v1 DR+Affine (Physics)", "day2_eval_enhanced_dr_10k", "physics_perturb"),
        ("Enhanced v2 DR+Photo (Physics)", "day2_eval_enhanced_v2_photo_10k", "physics_perturb"),
    ]

    # Count reward stages per row
    stage_keys = [4, 2, 1, 0]  # Success -> Lifted/Drop -> Touch -> Missed
    stage_meta = {
        4: ("R=4: Transfer Success", "#009E73", "white"),
        2: ("R=2: Lifted / Dropped at Handover", "#E69F00", "#1F2937"),
        1: ("R=1: Touched Only (No Lift)", "#56B4E9", "#1F2937"),
        0: ("R=0: Missed Grasp / No Touch", "#D55E00", "white"),
    }

    counts_matrix = []
    labels = []
    for label, exp_key, cond in rows_spec:
        eps = data[exp_key][cond]["episodes"]
        cnt = Counter(int(round(ep["max_reward"])) for ep in eps)
        n = len(eps)
        counts_matrix.append([cnt.get(k, 0) / n * 100.0 for k in stage_keys])
        labels.append(label)

    counts_arr = np.array(counts_matrix)  # shape (N, 4)

    fig, ax = plt.subplots(figsize=(12.6, 6.2))
    y = np.arange(len(rows_spec))[::-1]

    left = np.zeros(len(rows_spec))
    for s_idx, sk in enumerate(stage_keys):
        s_label, s_color, txt_color = stage_meta[sk]
        vals = counts_arr[:, s_idx]
        ax.barh(y, vals, left=left, height=0.66, color=s_color, edgecolor="white", linewidth=0.8, label=s_label, zorder=3)
        for yi, l_val, v in zip(y, left, vals):
            if v >= 10.0:
                n_ep = int(round(v / 5.0))  # out of 20
                ax.text(
                    l_val + v / 2.0,
                    yi,
                    f"{v:.0f}% ({n_ep})",
                    ha="center",
                    va="center",
                    fontsize=8.2,
                    fontweight="bold",
                    color=txt_color,
                    zorder=4,
                )
        left += vals

    # Subtle horizontal dividers between the 3 conceptual blocks
    # Row indices from top: 0..6 (7 rows), 7..9 (3 rows), 10..11 (2 rows)
    # In reversed y coords: divider between index 6 and 7 -> y = (5 + 4)/2 = 4.5; between 9 and 10 -> y = 1.5
    for y_div in [4.5, 1.5]:
        ax.axhline(y_div, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=2)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Episode Distribution by Highest Task Stage Reached (%, count out of 20)")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.grid(axis="x", alpha=0.25, linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=4,
        fontsize=8.6,
        frameon=True,
    )
    ax.set_title(
        "Quantitative Failure-Stage Breakdown Across Policies and Perturbation Regimes",
        pad=44,
        fontsize=12.5,
        fontweight="bold",
    )
    save_and_mirror(fig, "fig3_failure_stage_breakdown.png")


def plot_fig4_smoothness_pareto(data: dict[str, dict[str, dict]]) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.8))

    points = [
        # (label, exp_key, family, marker, color, (dx_pt, dy_pt), ha)
        ("Baseline RHC-20", "day3_eval_baseline_10k_rhc20", "Baseline / Inference", "o", C_BLUE, (9, 3), "left"),
        ("Baseline TE (m=0.01)", "day2_eval_baseline_10k_te", "Baseline / Inference", "o", C_BLUE, (6, -16), "left"),
        ("Baseline Open-Loop", "day2_eval_baseline_10k", "Baseline / Inference", "o", C_BLUE, (-10, -14), "right"),
        ("Chunk-50", "day3_eval_chunk50_10k", "Chunk Ablation", "s", C_PURPLE, (-10, 2), "right"),
        ("Chunk-10", "day3_eval_chunk10_10k", "Chunk Ablation", "s", C_PURPLE, (10, 0), "left"),
        ("Data-25", "day3_eval_data25_10k", "Data Scale", "^", C_GREEN, (10, 3), "left"),
        ("Data-10", "day3_eval_data10_10k", "Data Scale", "^", C_GREEN, (10, -2), "left"),
        ("Enhanced v1\n(DR + Affine)", "day2_eval_enhanced_dr_10k", "DR Models", "D", C_VERMILION, (10, 2), "left"),
        ("Enhanced v2\n(DR + Photo)", "day2_eval_enhanced_v2_photo_10k", "DR Models", "D", C_VERMILION, (-10, 2), "right"),
        ("Enhanced v2 + TE", "day2_eval_enhanced_v2_photo_10k_te", "DR Models", "D", C_VERMILION, (10, 0), "left"),
    ]

    plotted_families = set()
    coords: dict[str, tuple[float, float]] = {}

    for label, exp_key, family, marker, color, (dx, dy), ha in points:
        row = data[exp_key]["id"]
        x_val = row["avg_smoothness_d2"]
        y_val = row["success_rate"]
        coords[exp_key] = (x_val, y_val)

        leg_label = family if family not in plotted_families else None
        plotted_families.add(family)

        ax.scatter(
            x_val,
            y_val,
            s=88,
            marker=marker,
            color=color,
            edgecolors="white",
            linewidth=0.9,
            label=leg_label,
            zorder=5,
        )
        ax.annotate(
            f"{label} ({y_val:.0f}%)",
            xy=(x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if "Baseline" in label else "normal",
            color=C_DARK,
            ha=ha,
            va="center",
            zorder=6,
        )

    # 3 diagnostic arrows
    base_xy = coords["day2_eval_baseline_10k"]
    te_xy = coords["day2_eval_baseline_10k_te"]
    rhc_xy = coords["day3_eval_baseline_10k_rhc20"]
    v1_xy = coords["day2_eval_enhanced_dr_10k"]
    v2_xy = coords["day2_eval_enhanced_v2_photo_10k"]

    # Arrow 1: Baseline Open-Loop -> Baseline TE
    ax.annotate(
        "",
        xy=(te_xy[0] * 1.18, te_xy[1] + 0.5),
        xytext=(base_xy[0] * 0.88, base_xy[1] + 1.0),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4, linestyle="--", connectionstyle="arc3,rad=0.14"),
        zorder=4,
    )
    ax.text(
        2.5e-4,
        91.5,
        "Temporal Ensemble:\n26x smoother, +10% ID",
        fontsize=8.1,
        color=C_BLUE,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec=C_BLUE, lw=0.8),
    )

    # Arrow 2: Baseline Open-Loop -> Baseline RHC-20
    ax.annotate(
        "",
        xy=(rhc_xy[0], rhc_xy[1] - 2.5),
        xytext=(base_xy[0], base_xy[1] + 2.5),
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.4, connectionstyle="arc3,rad=-0.2"),
        zorder=4,
    )
    ax.text(
        9.0e-4,
        88.0,
        "RHC-20:\n+25% ID",
        fontsize=8.0,
        color=C_GREEN,
        fontweight="bold",
        ha="right",
    )

    # Arrow 3: Enhanced v1 -> Enhanced v2
    ax.annotate(
        "",
        xy=(v2_xy[0] * 1.12, v2_xy[1] + 1.2),
        xytext=(v1_xy[0] * 0.90, v1_xy[1] + 0.8),
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.4, linestyle="--", connectionstyle="arc3,rad=0.18"),
        zorder=4,
    )
    ax.text(
        5.1e-3,
        32.5,
        "Drop RandomAffine:\n-57% jitter",
        fontsize=8.0,
        color=C_VERMILION,
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec=C_VERMILION, lw=0.8),
    )

    ax.set_xscale("log")
    ax.set_xlim(2.5e-5, 2.0e-2)
    ax.set_ylim(-2, 106)
    ax.set_xlabel(r"Action Smoothness $d_2$ (log scale; $\leftarrow$ Smoother / Less Jitter)")
    ax.set_ylabel("Standard ID Success Rate (%)")
    ax.grid(True, which="major", alpha=0.3, linestyle="--", zorder=0)
    ax.grid(True, which="minor", alpha=0.12, linestyle=":", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="center left", fontsize=8.8, frameon=True)
    ax.set_title(
        "Smoothness vs. Success Rate Pareto Frontier (Standard ID, n=20 eps)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    save_and_mirror(fig, "fig4_smoothness_vs_success_pareto.png")


def plot_fig5_act_vs_diffusion(data: dict[str, dict[str, dict]]) -> None:
    fig = plt.figure(figsize=(17.2, 5.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.18, 1.05], wspace=0.42)

    # ------------------------------------------------------------------
    # Panel (a): ID Success Rate & Convergence (10K vs 20K Steps)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0])
    models_a = [
        ("ACT RHC-20 + Photo (10K)", "day4_eval_act_photo_rhc20", C_GREEN),
        ("ACT TE m=0.01 (10K)", "day2_eval_baseline_10k_te", C_SKY),
        ("ACT Open-Loop (10K)", "day2_eval_baseline_10k", C_BLUE),
        ("Diffusion DDPM-100 (20K)", "day4_eval_diffusion_20k_ddpm100", C_VERMILION),
        ("Diffusion DDIM-16 (20K)", "day4_eval_diffusion_20k_ddim16", C_ORANGE),
        ("Diffusion DDIM-16 (10K)", "day4_eval_diffusion_10k_ddim16", "#D1D5DB"),
    ]
    y_a = np.arange(len(models_a))[::-1]
    srs_a = [data[k]["id"]["success_rate"] for _, k, _ in models_a]
    cols_a = [c for _, _, c in models_a]

    bars = ax_a.barh(y_a, srs_a, height=0.58, color=cols_a, edgecolor="white", linewidth=0.8, zorder=3)
    for bar, sr in zip(bars, srs_a):
        w_val = bar.get_width()
        ax_a.text(
            w_val + 2.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{sr:.0f}%" + (" (20/20)" if sr >= 100.0 else ""),
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=C_DARK,
        )

    ax_a.axhline(2.5, color="#9CA3AF", linestyle="--", linewidth=1.0, zorder=2)
    ax_a.text(
        122,
        0.0,
        "Peak VRAM:\nACT 2.10 GB\nDiffusion 4.91 GB",
        ha="right",
        va="center",
        fontsize=7.8,
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F9FAFB", ec="#D1D5DB", lw=0.8),
    )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for lbl, _, _ in models_a], fontsize=8.8)
    ax_a.set_xlim(0, 126)
    ax_a.set_xlabel("Standard ID Success Rate (%)")
    ax_a.grid(axis="x", alpha=0.3, linestyle="--", zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title("(a) ID Accuracy & Convergence Speed", pad=10)

    # ------------------------------------------------------------------
    # Panel (b): Chunk Latency (p99 ms) vs Action Jitter (d2) [Log-Log]
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[1])
    pts_b = [
        (
            "ACT Open-Loop (70%)",
            data["day4_bench_act_openloop_hz"]["id"]["max_chunk_ms"],
            data["day2_eval_baseline_10k"]["id"]["avg_smoothness_d2"],
            C_BLUE,
            "o",
            (6, 12),
            "left",
        ),
        (
            "ACT RHC-20 Photo (100%)",
            data["day4_eval_act_photo_rhc20"]["id"]["max_chunk_ms"],
            data["day4_eval_act_photo_rhc20"]["id"]["avg_smoothness_d2"],
            C_GREEN,
            "*",
            (8, -14),
            "left",
        ),
        (
            "ACT TE m=0.01 (80%)",
            data["day4_bench_act_te_hz"]["id"]["max_chunk_ms"],
            data["day2_eval_baseline_10k_te"]["id"]["avg_smoothness_d2"],
            C_SKY,
            "s",
            (8, 2),
            "left",
        ),
        (
            "Diffusion DDIM-16 (70%)",
            data["day4_eval_diffusion_20k_ddim16"]["id"]["max_chunk_ms"],
            data["day4_eval_diffusion_20k_ddim16"]["id"]["avg_smoothness_d2"],
            C_ORANGE,
            "D",
            (-6, 14),
            "center",
        ),
        (
            "Diffusion DDPM-100 (95%)",
            data["day4_eval_diffusion_20k_ddpm100"]["id"]["max_chunk_ms"],
            data["day4_eval_diffusion_20k_ddpm100"]["id"]["avg_smoothness_d2"],
            C_VERMILION,
            "D",
            (-8, -16),
            "right",
        ),
    ]

    # Shade real-time 50 Hz budget zone (<= 20 ms)
    ax_b.axvspan(5.0, 20.0, color="#ECFDF5", alpha=0.75, zorder=0)
    ax_b.axvline(20.0, color="#DC2626", linestyle="--", linewidth=1.3, zorder=2)
    ax_b.text(
        21.8,
        1.15e-2,
        "50 Hz Real-Time\nBudget (20 ms)",
        color="#DC2626",
        fontsize=8.0,
        fontweight="bold",
        va="top",
        ha="left",
    )
    ax_b.text(
        10.5,
        2.5e-5,
        "50 Hz Safe",
        color=C_GREEN,
        fontsize=7.9,
        fontweight="bold",
        ha="center",
        va="bottom",
    )

    for lbl, xv, yv, col, mk, (dx, dy), ha in pts_b:
        sz = 160 if mk == "*" else 85
        ax_b.scatter(xv, yv, s=sz, marker=mk, color=col, edgecolors="white", linewidth=0.9, zorder=5)
        ax_b.annotate(
            lbl,
            xy=(xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold" if ("100%" in lbl or "DDPM" in lbl) else "normal",
            color=C_DARK,
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            zorder=6,
        )

    # Arrow from DDPM-100 -> DDIM-16
    ddpm_x = data["day4_eval_diffusion_20k_ddpm100"]["id"]["max_chunk_ms"]
    ddpm_y = data["day4_eval_diffusion_20k_ddpm100"]["id"]["avg_smoothness_d2"]
    ddim_x = data["day4_eval_diffusion_20k_ddim16"]["id"]["max_chunk_ms"]
    ddim_y = data["day4_eval_diffusion_20k_ddim16"]["id"]["avg_smoothness_d2"]
    ax_b.annotate(
        "",
        xy=(ddim_x * 1.15, ddim_y * 0.85),
        xytext=(ddpm_x * 0.85, ddpm_y * 1.25),
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.4, linestyle="--", connectionstyle="arc3,rad=0.18"),
        zorder=4,
    )
    ax_b.text(
        760,
        4.6e-3,
        "DDIM-16:\n7.1x faster chunk\n-25% ID, 10.7x rougher",
        fontsize=7.8,
        color=C_VERMILION,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.24", fc="#FEF2F2", ec=C_VERMILION, lw=0.8),
    )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(5.5, 1900)
    ax_b.set_ylim(2.0e-5, 1.8e-2)
    ax_b.set_xlabel("Single-Chunk Replanning Latency p99 (ms, log scale)")
    ax_b.set_ylabel(r"Action Jitter $d_2$ (log scale; $\downarrow$ smoother)")
    ax_b.grid(True, which="major", alpha=0.3, linestyle="--", zorder=1)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title("(b) Real-Time Latency vs. Smoothness", pad=10)

    # ------------------------------------------------------------------
    # Panel (c): 4-Axis Engineering Radar Chart
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[2], projection="polar")
    ax_c.set_theta_offset(np.pi / 2.0)  # Top = 0 deg
    ax_c.set_theta_direction(-1)  # Clockwise: Top -> Right -> Bottom -> Left

    categories = [
        "ID Accuracy",
        "Control Speed\n(log Hz)",
        "Smoothness\n(-log d2)",
        "Train Efficiency\n(VRAM & Steps)",
    ]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]

    def norm_speed(hz: float) -> float:
        return float(np.clip((np.log10(hz) - np.log10(15.0)) / (np.log10(1500.0) - np.log10(15.0)), 0.05, 1.0))

    def norm_smooth(d2: float) -> float:
        return float(np.clip((-np.log10(d2) - 2.0) / (4.4 - 2.0), 0.05, 1.0))

    radar_series = [
        (
            "ACT RHC-20 + Photo",
            [
                data["day4_eval_act_photo_rhc20"]["id"]["success_rate"] / 100.0,
                norm_speed(data["day4_eval_act_photo_rhc20"]["id"]["effective_hz"]),
                norm_smooth(data["day4_eval_act_photo_rhc20"]["id"]["avg_smoothness_d2"]),
                0.95,  # 2.10 GB VRAM, 10K convergence
            ],
            C_GREEN,
            "-",
            0.16,
        ),
        (
            "ACT TE (m=0.01)",
            [
                data["day2_eval_baseline_10k_te"]["id"]["success_rate"] / 100.0,
                norm_speed(data["day4_bench_act_te_hz"]["id"]["effective_hz"]),
                norm_smooth(data["day2_eval_baseline_10k_te"]["id"]["avg_smoothness_d2"]),
                0.95,
            ],
            C_BLUE,
            "--",
            0.08,
        ),
        (
            "Diffusion DDPM-100",
            [
                data["day4_eval_diffusion_20k_ddpm100"]["id"]["success_rate"] / 100.0,
                norm_speed(data["day4_eval_diffusion_20k_ddpm100"]["id"]["effective_hz"]),
                norm_smooth(data["day4_eval_diffusion_20k_ddpm100"]["id"]["avg_smoothness_d2"]),
                0.40,  # 4.91 GB VRAM, 20K convergence
            ],
            C_VERMILION,
            "-",
            0.12,
        ),
        (
            "Diffusion DDIM-16",
            [
                data["day4_eval_diffusion_20k_ddim16"]["id"]["success_rate"] / 100.0,
                norm_speed(data["day4_eval_diffusion_20k_ddim16"]["id"]["effective_hz"]),
                norm_smooth(data["day4_eval_diffusion_20k_ddim16"]["id"]["avg_smoothness_d2"]),
                0.40,
            ],
            C_ORANGE,
            ":",
            0.06,
        ),
    ]

    for lbl, vals, col, ls, alpha in radar_series:
        v_closed = vals + vals[:1]
        ax_c.plot(angles, v_closed, color=col, linewidth=2.0, linestyle=ls, label=lbl, zorder=4)
        ax_c.fill(angles, v_closed, color=col, alpha=alpha, zorder=3)

    ax_c.set_xticks(angles[:-1])
    ax_c.set_xticklabels(categories, fontsize=8.4, fontweight="bold", color=C_DARK)
    ax_c.tick_params(axis="x", pad=22)
    ax_c.set_ylim(0, 1.05)
    ax_c.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax_c.set_yticklabels(["0.25", "0.50", "0.75", "1.0"], fontsize=7.5, color=C_GRAY)
    ax_c.set_rlabel_position(45)
    ax_c.grid(color="#D1D5DB", linestyle="--", linewidth=0.8)
    ax_c.spines["polar"].set_color("#9CA3AF")
    ax_c.set_title("(c) 4-Axis Engineering Radar", pad=28)
    ax_c.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=8.0,
        frameon=True,
    )

    fig.suptitle(
        "Head-to-Head Comparison: ACT vs. Diffusion Policy on AlohaTransferCube-v0 (RTX 5060 8 GB)",
        fontsize=13.2,
        fontweight="bold",
        y=1.03,
    )
    save_and_mirror(fig, "fig5_act_vs_diffusion_head2head.png")


def main() -> None:
    setup_style()
    data = load_all_results()
    plot_fig1_mechanism_ablations(data)
    plot_fig2_ood_robustness_matrix(data)
    plot_fig3_failure_stage_breakdown(data)
    plot_fig4_smoothness_pareto(data)
    plot_fig5_act_vs_diffusion(data)
    print("All 5 figures generated successfully.")


if __name__ == "__main__":
    main()
