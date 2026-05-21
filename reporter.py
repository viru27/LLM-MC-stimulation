# =============================================================================
# reporter.py — Markdown report generator (STEP 6)
# =============================================================================
# Takes the statistical outputs and writes a human-readable Markdown report.
# This is what you'd share with stakeholders or include in a model card.

from typing import List
from statistics_engine import QuestionStats, OverallStats
from config import REPORT_FILE, N_TRIALS, TASK_MODEL, CONFIDENCE_LEVEL
from datetime import datetime


def generate_report(
    q_stats: List[QuestionStats],
    overall: OverallStats,
) -> str:
    """
    Build a Markdown evaluation report and write it to REPORT_FILE.
    Returns the report as a string.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    ci_pct = int(CONFIDENCE_LEVEL * 100)

    lines = [
        f"# Monte Carlo LLM Evaluation Report",
        f"",
        f"**Generated:** {now}  ",
        f"**Model evaluated:** `{TASK_MODEL}`  ",
        f"**Trials per question:** {N_TRIALS}  ",
        f"**Confidence level:** {ci_pct}%  ",
        f"",
        f"---",
        f"",
        f"## Executive Summary",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Overall mean score | **{overall.mean_of_means:.2f} / 10** |",
        f"| Score std deviation | {overall.overall_std:.2f} |",
        f'| P(score >= 7) — "good" answer rate | **{overall.avg_p_good:.0%}** |',
        f"| Average stability index | {overall.avg_stability:.2f} / 1.00 |",
        f"| Questions evaluated | {overall.n_questions} |",
        f"",
        f"### Interpretation",
        f"",
        _interpret_overall(overall),
        f"",
        f"---",
        f"",
        f"## Per-Question Results",
        f"",
    ]

    for i, qs in enumerate(q_stats, 1):
        rating = _star_rating(qs.mean)
        lines += [
            f"### Q{i}. {qs.question}",
            f"",
            f"| Stat | Value |",
            f"|------|-------|",
            f"| Mean score | {qs.mean:.2f}/10  {rating} |",
            f"| Std deviation | {qs.std:.2f} |",
            f"| {ci_pct}% Confidence interval | [{qs.ci_lower:.2f}, {qs.ci_upper:.2f}] |",
            f"| Min / Max | {qs.min_score:.1f} / {qs.max_score:.1f} |",
            f"| P(score ≥ 7) | {qs.p_good:.0%} |",
            f"| Stability index | {qs.stability:.2f} |",
            f"| Valid trials | {qs.n_valid} / {qs.n_trials} |",
            f"",
            f"**Score distribution:** `{_ascii_dist(qs.scores)}`",
            f"",
            f"**Verdict:** {_question_verdict(qs)}",
            f"",
        ]

    lines += [
        f"---",
        f"",
        f"## Methodology",
        f"",
        f"1. **Stochastic generation**: Each question was sent to `{TASK_MODEL}` "
        f"   with temperature={0.8} exactly {N_TRIALS} times.",
        f"2. **LLM-as-Judge scoring**: Each response was independently scored 0–10 "
        f"   by a judge model (temperature=0) using a structured rubric.",
        f"3. **Statistical aggregation**: Mean, std, and {ci_pct}% CI (t-distribution) "
        f"   were computed over the trial distribution.",
        f"4. **Stability index**: Computed as `1 – (std / mean)`. Values near 1 indicate "
        f"   low variance (reliable model); values near 0 indicate high variance.",
        f"",
        f"---",
        f"*Report generated automatically by the Monte Carlo LLM Evaluator.*",
    ]

    report = "\n".join(lines)

    with open(REPORT_FILE, "w") as f:
        f.write(report)

    print(f"\n  Report saved → {REPORT_FILE}")
    return report


# ── Helper formatters ──────────────────────────────────────────────────────────

def _star_rating(mean: float) -> str:
    if mean >= 9:   return "⭐⭐⭐⭐⭐"
    if mean >= 7:   return "⭐⭐⭐⭐"
    if mean >= 5:   return "⭐⭐⭐"
    if mean >= 3:   return "⭐⭐"
    return "⭐"


def _ascii_dist(scores: list, width: int = 20) -> str:
    """Render a tiny ASCII histogram in one line."""
    if not scores:
        return "(no data)"
    buckets = [0] * 11
    for s in scores:
        buckets[min(10, int(round(s)))] += 1
    max_count = max(buckets) or 1
    chars = []
    for i, c in enumerate(buckets):
        height = int((c / max_count) * 4)
        chars.append("█" * height if height else "░")
    return "  ".join(f"{i}:{c}" for i, c in zip(range(11), chars))


def _interpret_overall(overall: OverallStats) -> str:
    m = overall.mean_of_means
    p = overall.avg_p_good
    s = overall.avg_stability
    lines = []
    if m >= 8:
        lines.append(f"- ✅ **Strong performance**: Mean score {m:.2f}/10.")
    elif m >= 6:
        lines.append(f"- 🟡 **Moderate performance**: Mean score {m:.2f}/10. Room for improvement.")
    else:
        lines.append(f"- 🔴 **Weak performance**: Mean score {m:.2f}/10. Model needs improvement.")

    if p >= 0.8:
        lines.append(f"- ✅ **High reliability**: {p:.0%} of answers scored ≥ 7.")
    elif p >= 0.5:
        lines.append(f"- 🟡 **Mixed reliability**: Only {p:.0%} of answers scored ≥ 7.")
    else:
        lines.append(f"- 🔴 **Low reliability**: Only {p:.0%} of answers scored ≥ 7.")

    if s >= 0.8:
        lines.append(f"- ✅ **Highly stable**: Stability index {s:.2f} — very consistent outputs.")
    elif s >= 0.5:
        lines.append(f"- 🟡 **Moderately stable**: Stability index {s:.2f} — some variance.")
    else:
        lines.append(f"- 🔴 **Unstable**: Stability index {s:.2f} — high output variance.")

    return "\n".join(lines)


def _question_verdict(qs: QuestionStats) -> str:
    if qs.mean >= 8 and qs.stability >= 0.7:
        return "✅ Model handles this question reliably."
    elif qs.mean >= 6:
        return "🟡 Acceptable but inconsistent. Consider prompt tuning."
    else:
        return "🔴 Model struggles here. Needs improvement or retrieval augmentation."