# =============================================================================
# visualizer.py — Plotting score distributions (STEP 5)
# =============================================================================
# We visualize the Monte Carlo outputs as:
#   1. A violin plot — shows full distribution shape per question
#   2. A CI plot    — means with 95% confidence intervals
#   3. A histogram  — overall score distribution across all trials
#
# Why visualise?
#   A single number hides everything important. The shape of the distribution
#   tells you if the model is:
#     • Bimodal   → sometimes nails it, sometimes fails completely
#     • Left-skewed → usually good but occasional bad outliers
#     • Narrow    → very consistent (high stability)

import math
import os
from typing import List

# matplotlib is part of the standard data-science stack
try:
    import matplotlib
    matplotlib.use("Agg")   # Non-interactive backend (works in any environment)
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARN] matplotlib not installed. Skipping plots. pip install matplotlib")

from statistics_engine import QuestionStats, OverallStats
from config import PLOT_FILE, OUTPUT_DIR


def plot_all(q_stats: List[QuestionStats], overall: OverallStats) -> None:
    """Generate and save a 3-panel diagnostic figure."""
    if not HAS_MPL:
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#0f1117")

    _plot_violin(fig, q_stats)
    _plot_ci(fig, q_stats)
    _plot_histogram(fig, q_stats)
    _add_title(fig, overall)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(PLOT_FILE, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  Plot saved → {PLOT_FILE}")


# ── Panel 1: Violin plot ───────────────────────────────────────────────────────

def _plot_violin(fig: "plt.Figure", q_stats: List[QuestionStats]) -> None:
    ax = fig.add_subplot(2, 2, (1, 2))   # Spans top half

    data   = [qs.scores for qs in q_stats if qs.scores]
    labels = [f"Q{i+1}" for i, qs in enumerate(q_stats) if qs.scores]

    if not data:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", color="white")
        return

    parts = ax.violinplot(data, positions=range(1, len(data) + 1),
                          showmeans=True, showmedians=True, showextrema=True)

    # Style the violin bodies
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(f"hsl({(i * 60) % 360}, 70%, 55%)")
        pc.set_alpha(0.75)

    for key in ("cmeans", "cmedians", "cmins", "cmaxes", "cbars"):
        if key in parts:
            parts[key].set_color("white")
            parts[key].set_linewidth(1.2)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, color="white", fontsize=11)
    ax.set_ylabel("Score (0–10)", color="white", fontsize=11)
    ax.set_ylim(-0.5, 10.5)
    ax.set_title("Score Distribution per Question  (Violin Plot)", color="white",
                 fontsize=13, fontweight="bold")
    ax.set_facecolor("#1a1e2e")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    # Add question labels below plot
    for i, qs in enumerate([qs for qs in q_stats if qs.scores]):
        ax.text(i + 1, -0.35, qs.question[:35] + "…",
                ha="center", va="top", fontsize=7, color="#aaa", rotation=12)


# ── Panel 2: Mean + CI plot ────────────────────────────────────────────────────

def _plot_ci(fig: "plt.Figure", q_stats: List[QuestionStats]) -> None:
    ax = fig.add_subplot(2, 2, 3)

    valid = [qs for qs in q_stats if qs.n_valid > 0]
    if not valid:
        return

    labels   = [f"Q{i+1}" for i in range(len(valid))]
    means    = [qs.mean for qs in valid]
    ci_lower = [qs.mean - qs.ci_lower for qs in valid]
    ci_upper = [qs.ci_upper - qs.mean for qs in valid]

    colors = ["#4ec9b0" if m >= 7 else "#f48771" if m < 5 else "#dcdcaa"
              for m in means]

    ax.barh(labels, means, xerr=[ci_lower, ci_upper],
            color=colors, alpha=0.85, capsize=6,
            error_kw={"ecolor": "white", "elinewidth": 1.5})

    ax.axvline(7, color="#4ec9b0", linestyle="--", linewidth=1, alpha=0.5,
               label="Good threshold (7)")
    ax.set_xlim(0, 10)
    ax.set_xlabel("Mean Score  (error bars = 95% CI)", color="white", fontsize=10)
    ax.set_title("Mean Score ± 95% Confidence Interval", color="white",
                 fontsize=12, fontweight="bold")
    ax.set_facecolor("#1a1e2e")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    legend = ax.legend(fontsize=9, facecolor="#2d2d2d", labelcolor="white")


# ── Panel 3: Overall histogram ─────────────────────────────────────────────────

def _plot_histogram(fig: "plt.Figure", q_stats: List[QuestionStats]) -> None:
    ax = fig.add_subplot(2, 2, 4)

    all_scores = [s for qs in q_stats for s in qs.scores]
    if not all_scores:
        return

    n, bins, patches = ax.hist(all_scores, bins=11, range=(-0.5, 10.5),
                                color="#569cd6", edgecolor="#1a1e2e", linewidth=0.5)

    # Colour bars: red for bad, yellow for ok, green for good
    for patch, left_edge in zip(patches, bins):
        if left_edge < 4:
            patch.set_facecolor("#f48771")
        elif left_edge < 7:
            patch.set_facecolor("#dcdcaa")
        else:
            patch.set_facecolor("#4ec9b0")

    mean_all = sum(all_scores) / len(all_scores)
    ax.axvline(mean_all, color="white", linestyle="--", linewidth=1.5,
               label=f"Overall mean = {mean_all:.2f}")

    ax.set_xlabel("Score", color="white", fontsize=10)
    ax.set_ylabel("Frequency", color="white", fontsize=10)
    ax.set_title("Overall Score Distribution (All Trials)", color="white",
                 fontsize=12, fontweight="bold")
    ax.set_facecolor("#1a1e2e")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    ax.legend(fontsize=9, facecolor="#2d2d2d", labelcolor="white")

    # Legend patches
    patches_leg = [
        mpatches.Patch(color="#f48771", label="Poor  (0–3)"),
        mpatches.Patch(color="#dcdcaa", label="OK    (4–6)"),
        mpatches.Patch(color="#4ec9b0", label="Good  (7–10)"),
    ]
    ax.legend(handles=patches_leg, fontsize=8, facecolor="#2d2d2d", labelcolor="white")


# ── Figure title ───────────────────────────────────────────────────────────────

def _add_title(fig: "plt.Figure", overall: OverallStats) -> None:
    fig.suptitle(
        f"Monte Carlo LLM Evaluation  |  "
        f"Overall mean = {overall.mean_of_means:.2f}/10  |  "
        f"P(good) = {overall.avg_p_good:.0%}  |  "
        f"Stability = {overall.avg_stability:.2f}",
        color="white", fontsize=14, fontweight="bold",
        y=0.98,
    )
