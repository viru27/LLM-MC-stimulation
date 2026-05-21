#!/usr/bin/env python3
# =============================================================================
# demo_standalone.py — Fully self-contained demo (only needs matplotlib)
# =============================================================================
# This file has ZERO external dependencies except matplotlib.
# It re-implements all the core logic inline so you can run it immediately.
#
# Usage:
#   pip install matplotlib
#   python demo_standalone.py

import os, sys, json, math, random

# Try matplotlib
try:
    import matplotlib  # type: ignore[import-untyped]
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # type: ignore[import-untyped]
    import matplotlib.patches as mpatches  # type: ignore[import-untyped]
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARN] matplotlib not installed. pip install matplotlib")

random.seed(42)
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# STEP 1: CONFIGURATION
# =============================================================================
# Define what we're evaluating and how many trials to run.
N_TRIALS = 30
CONFIDENCE_LEVEL = 0.95

# Our "dataset" — each question has a simulated mean/std to mimic real LLM behaviour
# In a real run, these scores come from an LLM judge.
QUESTIONS = [
    {
        "question":         "What is the capital of France?",
        "reference_answer": "Paris",
        "sim_mean": 9.2,   # This question is easy → model usually scores well
        "sim_std":  0.6,   # Low variance → very consistent
    },
    {
        "question":         "Explain transformer neural networks in 2 sentences.",
        "reference_answer": "A transformer uses self-attention to process sequences in parallel...",
        "sim_mean": 7.1,
        "sim_std":  1.8,   # Medium variance
    },
    {
        "question":         "What are the three laws of thermodynamics?",
        "reference_answer": "1st: Energy conservation. 2nd: Entropy increases. 3rd: Zero entropy at 0K.",
        "sim_mean": 6.5,
        "sim_std":  2.1,
    },
    {
        "question":         "Write a Python function to reverse a string.",
        "reference_answer": "def reverse_string(s): return s[::-1]",
        "sim_mean": 8.4,
        "sim_std":  1.0,
    },
    {
        "question":         "What causes a solar eclipse?",
        "reference_answer": "The Moon passes between Earth and the Sun, blocking sunlight.",
        "sim_mean": 5.3,
        "sim_std":  2.8,   # High variance → sometimes nails it, sometimes fails
    },
]

# =============================================================================
# STEP 2: MONTE CARLO SAMPLING
# =============================================================================
# In a real run, each trial calls the LLM and gets a stochastic response.
# Here, we simulate that with random.gauss() using known mean/std.
#
# The key insight: because temperature > 0, the SAME prompt gives DIFFERENT
# scores each time. We run N=30 trials to observe the full distribution.

print("\n" + "=" * 70)
print("  MONTE CARLO LLM EVALUATION — DEMO (synthetic data)")
print("=" * 70)

def simulate_trial_scores(mean: float, std: float, n: int) -> list:
    """Simulate LLM judge scores for N trials of one question."""
    scores = []
    for _ in range(n):
        s = random.gauss(mean, std)
        scores.append(round(max(0.0, min(10.0, s)), 1))   # Clamp to [0, 10]
    return scores

all_question_data = []

print(f"\nSTEP 2: Running {N_TRIALS} trials per question...")
for i, item in enumerate(QUESTIONS, 1):
    scores = simulate_trial_scores(item["sim_mean"], item["sim_std"], N_TRIALS)
    item["scores"] = scores
    all_question_data.append(item)
    print(f"  Q{i}: {item['question'][:55]}…  "
          f"→ {N_TRIALS} trials collected")

# =============================================================================
# STEP 3: STORE RAW RESULTS
# =============================================================================
# Save every single trial score so we can re-analyse without re-running.

raw_output = []
for item in all_question_data:
    raw_output.append({
        "question":         item["question"],
        "reference_answer": item["reference_answer"],
        "trials": [
            {"trial_index": i + 1, "score": s}
            for i, s in enumerate(item["scores"])
        ]
    })

raw_path = f"{OUTPUT_DIR}/raw_trial_results.json"
with open(raw_path, "w") as f:
    json.dump(raw_output, f, indent=2)
print(f"\nSTEP 3: Raw results saved → {raw_path}")

# =============================================================================
# STEP 4: STATISTICAL ANALYSIS
# =============================================================================
# For each question, compute the full statistical profile from the score list.

T_TABLE_95 = {5:2.776, 10:2.228, 15:2.145, 20:2.086, 25:2.060,
              30:2.042, 40:2.021, 50:2.009}

def t_critical(n):
    for k in sorted(T_TABLE_95):
        if n <= k:
            return T_TABLE_95[k]
    return 1.96

def analyse(question: str, scores: list) -> dict:
    n    = len(scores)
    mean = sum(scores) / n
    var  = sum((s - mean)**2 for s in scores) / max(n - 1, 1)
    std  = math.sqrt(var)
    se   = std / math.sqrt(n)
    tc   = t_critical(n)
    margin = tc * se
    p_good = sum(1 for s in scores if s >= 7) / n
    cv     = (std / mean) if mean > 0 else 0
    stability = max(0.0, 1.0 - cv)
    return {
        "question":  question,
        "n":         n,
        "mean":      round(mean, 3),
        "std":       round(std, 3),
        "min":       min(scores),
        "max":       max(scores),
        "ci_lower":  round(max(0, mean - margin), 3),
        "ci_upper":  round(min(10, mean + margin), 3),
        "p_good":    round(p_good, 3),
        "stability": round(stability, 3),
        "scores":    scores,
    }

print("\nSTEP 4: Statistical Analysis")
print("-" * 70)
stats_list = []
for i, item in enumerate(all_question_data, 1):
    s = analyse(item["question"], item["scores"])
    stats_list.append(s)
    print(f"  Q{i}: mean={s['mean']:.2f}  std={s['std']:.2f}  "
          f"CI=[{s['ci_lower']:.2f}, {s['ci_upper']:.2f}]  "
          f"P(>=7)={s['p_good']:.0%}  stability={s['stability']:.2f}")

# Overall summary
means    = [s["mean"]      for s in stats_list]
p_goods  = [s["p_good"]    for s in stats_list]
stabs    = [s["stability"] for s in stats_list]
grand_mean = sum(means) / len(means)
avg_p_good = sum(p_goods) / len(p_goods)
avg_stab   = sum(stabs) / len(stabs)

print(f"\n  OVERALL MEAN  : {grand_mean:.2f}/10")
print(f"  AVG P(good)   : {avg_p_good:.0%}")
print(f"  AVG STABILITY : {avg_stab:.2f}")

stats_out = {"per_question": stats_list,
             "overall": {"mean": grand_mean, "p_good": avg_p_good, "stability": avg_stab}}
with open(f"{OUTPUT_DIR}/statistical_summary.json", "w") as f:
    json.dump({k: v for k, v in stats_out.items() if k != "scores"}, f, indent=2, default=str)

# =============================================================================
# STEP 5: VISUALISATION
# =============================================================================

if HAS_MPL:
    print("\nSTEP 5: Generating plots…")

    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#0f1117")
    COLORS = ["#4ec9b0", "#569cd6", "#dcdcaa", "#c586c0", "#f48771"]

    # ── Panel 1: Violin plot ──────────────────────────────────────────────────
    ax1 = fig.add_subplot(2, 2, (1, 2))
    data   = [s["scores"] for s in stats_list]
    labels = [f"Q{i+1}" for i in range(len(stats_list))]
    parts  = ax1.violinplot(data, positions=range(1, len(data)+1),
                            showmeans=True, showmedians=True, showextrema=True)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(COLORS[i % len(COLORS)])
        pc.set_alpha(0.75)
    for key in ("cmeans","cmedians","cmins","cmaxes","cbars"):
        if key in parts:
            parts[key].set_color("white"); parts[key].set_linewidth(1.2)
    ax1.set_xticks(range(1, len(labels)+1))
    ax1.set_xticklabels(labels, color="white", fontsize=12)
    ax1.set_ylabel("Score (0–10)", color="white", fontsize=11)
    ax1.set_ylim(-1, 11)
    ax1.set_title("Score Distribution per Question  (Violin = full shape, white line = median)",
                  color="white", fontsize=13, fontweight="bold")
    ax1.set_facecolor("#1a1e2e")
    ax1.tick_params(colors="white")
    for sp in ax1.spines.values(): sp.set_edgecolor("#444")
    # Question labels below
    for i, s in enumerate(stats_list):
        ax1.text(i+1, -0.7, s["question"][:38]+"…", ha="center", va="top",
                 fontsize=7, color="#aaa", rotation=10)

    # ── Panel 2: CI plot ──────────────────────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 3)
    means_    = [s["mean"]     for s in stats_list]
    ci_lo     = [s["mean"] - s["ci_lower"] for s in stats_list]
    ci_hi     = [s["ci_upper"] - s["mean"] for s in stats_list]
    bar_colors= ["#4ec9b0" if m >= 7 else "#f48771" if m < 5 else "#dcdcaa" for m in means_]
    ax2.barh(labels, means_, xerr=[ci_lo, ci_hi], color=bar_colors, alpha=0.85, capsize=6,
             error_kw={"ecolor":"white","elinewidth":1.5})
    ax2.axvline(7, color="#4ec9b0", linestyle="--", linewidth=1.2, alpha=0.6, label="Good (≥7)")
    ax2.set_xlim(0, 10)
    ax2.set_xlabel("Mean Score  (error bars = 95% CI)", color="white", fontsize=10)
    ax2.set_title("Mean ± 95% Confidence Interval", color="white", fontsize=12, fontweight="bold")
    ax2.set_facecolor("#1a1e2e")
    ax2.tick_params(colors="white")
    ax2.xaxis.label.set_color("white")
    for sp in ax2.spines.values(): sp.set_edgecolor("#444")
    ax2.legend(fontsize=9, facecolor="#2d2d2d", labelcolor="white")

    # ── Panel 3: Histogram ────────────────────────────────────────────────────
    ax3 = fig.add_subplot(2, 2, 4)
    all_scores = [s for qs in stats_list for s in qs["scores"]]
    n_hist, bins, patches_ = ax3.hist(all_scores, bins=11, range=(-0.5,10.5),
                                       color="#569cd6", edgecolor="#1a1e2e", linewidth=0.5)
    for patch, edge in zip(patches_, bins):
        if edge < 4:   patch.set_facecolor("#f48771")
        elif edge < 7: patch.set_facecolor("#dcdcaa")
        else:          patch.set_facecolor("#4ec9b0")
    overall_mean = sum(all_scores) / len(all_scores)
    ax3.axvline(overall_mean, color="white", linestyle="--", linewidth=1.5,
                label=f"Mean = {overall_mean:.2f}")
    ax3.set_xlabel("Score", color="white", fontsize=10)
    ax3.set_ylabel("Frequency", color="white", fontsize=10)
    ax3.set_title("Overall Score Distribution (All Trials)", color="white",
                  fontsize=12, fontweight="bold")
    ax3.set_facecolor("#1a1e2e")
    ax3.tick_params(colors="white")
    for sp in ax3.spines.values(): sp.set_edgecolor("#444")
    patches_leg = [mpatches.Patch(color="#f48771", label="Poor (0–3)"),
                   mpatches.Patch(color="#dcdcaa", label="OK (4–6)"),
                   mpatches.Patch(color="#4ec9b0", label="Good (7–10)")]
    ax3.legend(handles=patches_leg, fontsize=9, facecolor="#2d2d2d", labelcolor="white")

    fig.suptitle(
        f"Monte Carlo LLM Evaluation  |  Overall mean = {grand_mean:.2f}/10  |  "
        f"P(good) = {avg_p_good:.0%}  |  Stability = {avg_stab:.2f}",
        color="white", fontsize=14, fontweight="bold", y=0.98)

    plt.tight_layout(rect=[0,0.03,1,0.95])
    plot_path = f"{OUTPUT_DIR}/score_distributions.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Plot saved → {plot_path}")

# =============================================================================
# STEP 6: MARKDOWN REPORT
# =============================================================================

print("\nSTEP 6: Generating report…")

def verdict(s):
    if s["mean"] >= 8 and s["stability"] >= 0.7: return "✅ Reliable"
    elif s["mean"] >= 6: return "🟡 Moderate — prompt tuning may help"
    else: return "🔴 Needs improvement"

lines = [
    "# Monte Carlo LLM Evaluation Report\n",
    f"**Trials per question:** {N_TRIALS}  |  **Confidence:** 95%\n",
    "---\n",
    "## Overall Summary\n",
    f"| Metric | Value |",
    f"|--------|-------|",
    f"| Overall mean score | **{grand_mean:.2f} / 10** |",
    f"| P(score ≥ 7) — good-answer rate | **{avg_p_good:.0%}** |",
    f"| Average stability index | {avg_stab:.2f} / 1.00 |\n",
    "---\n",
    "## Per-Question Results\n",
]

for i, s in enumerate(stats_list, 1):
    lines += [
        f"### Q{i}. {s['question']}",
        f"| Stat | Value |",
        f"|------|-------|",
        f"| Mean | {s['mean']:.2f}/10 |",
        f"| Std deviation | {s['std']:.2f} |",
        f"| 95% CI | [{s['ci_lower']:.2f}, {s['ci_upper']:.2f}] |",
        f"| P(score ≥ 7) | {s['p_good']:.0%} |",
        f"| Stability | {s['stability']:.2f} |",
        f"**Verdict:** {verdict(s)}\n",
    ]

report = "\n".join(lines)
report_path = f"{OUTPUT_DIR}/mc_evaluation_report.md"
with open(report_path, "w") as f:
    f.write(report)
print(f"  Report saved → {report_path}")

# =============================================================================
# DONE
# =============================================================================
print("\n" + "=" * 70)
print("  ALL DONE 🎉")
print(f"  results/raw_trial_results.json   — every trial score")
print(f"  results/statistical_summary.json — stats per question")
print(f"  results/score_distributions.png  — 3-panel diagnostic plot")
print(f"  results/mc_evaluation_report.md  — human-readable report")
print("=" * 70 + "\n")
