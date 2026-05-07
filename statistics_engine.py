# =============================================================================
# statistics_engine.py — Statistical analysis of Monte Carlo results
# =============================================================================
# STEP 4 OF THE PIPELINE: Turning raw score lists into statistically
#                          meaningful summaries.
#
# Key concepts used here:
#
#   Mean        : Average score across N trials.
#   Std Dev     : How much scores vary. High std = unreliable model.
#   95% CI      : We are 95% confident the TRUE mean lies in this interval.
#                 Computed via the t-distribution (better than z for n<30).
#   Min/Max     : Best and worst-case performance.
#   P(score>=7) : Probability the model gives a "good" answer (score >= 7/10).
#   Stability   : 1 - (std / mean). Closer to 1 = more consistent.

import json
import math
from dataclasses import dataclass
from typing import List, Dict, Any

from monte_carlo import QuestionResult
from config import CONFIDENCE_LEVEL, STATS_FILE


# ── t-distribution critical values (for small n) ──────────────────────────────
# Pre-computed for common sample sizes and 95% CI (two-tailed, alpha=0.05)
# For large n, use 1.96 (z-score approximation)
T_TABLE_95 = {
    5: 2.776, 10: 2.228, 15: 2.145, 20: 2.086, 25: 2.060,
    30: 2.042, 40: 2.021, 50: 2.009, 60: 2.000, 120: 1.980,
}

def _t_critical(n: int, confidence: float = 0.95) -> float:
    """Return approximate t-critical value for df=n-1 at given confidence."""
    if n <= 1:
        return float("inf")
    # Find nearest key in table
    keys = sorted(T_TABLE_95.keys())
    for k in keys:
        if n <= k:
            return T_TABLE_95[k]
    return 1.96   # Large-n approximation


# ── Per-question statistics ────────────────────────────────────────────────────

@dataclass
class QuestionStats:
    question:       str
    n_trials:       int
    n_valid:        int          # Trials where judge returned parseable score
    mean:           float
    std:            float
    min_score:      float
    max_score:      float
    ci_lower:       float        # Lower bound of confidence interval
    ci_upper:       float        # Upper bound of confidence interval
    p_good:         float        # P(score >= 7)
    stability:      float        # 1 - coefficient of variation (0=chaotic, 1=stable)
    scores:         List[float]  # Raw score list (for plotting)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question":  self.question[:80],
            "n_trials":  self.n_trials,
            "n_valid":   self.n_valid,
            "mean":      round(self.mean, 3),
            "std":       round(self.std, 3),
            "min":       round(self.min_score, 1),
            "max":       round(self.max_score, 1),
            "ci_95":     [round(self.ci_lower, 3), round(self.ci_upper, 3)],
            "p_good":    round(self.p_good, 3),
            "stability": round(self.stability, 3),
        }


@dataclass
class OverallStats:
    """Aggregate stats across ALL questions."""
    n_questions:      int
    mean_of_means:    float
    overall_std:      float
    min_question_avg: float
    max_question_avg: float
    avg_p_good:       float
    avg_stability:    float
    weakest_question: str
    strongest_question: str


def compute_question_stats(
    qr: QuestionResult,
    confidence: float = CONFIDENCE_LEVEL,
) -> QuestionStats:
    """
    Compute descriptive statistics for one question's trial scores.

    The confidence interval uses the t-distribution with n-1 degrees of freedom.
    This is more conservative (wider) than the z-interval and is appropriate
    when the population std is unknown (which it always is here).

    CI formula:  mean ± t*(std / sqrt(n))
    """
    scores = qr.valid_scores
    n = len(scores)

    if n == 0:
        # Edge case: all trials failed to parse
        return QuestionStats(
            question=qr.question, n_trials=len(qr.trials), n_valid=0,
            mean=0, std=0, min_score=0, max_score=0,
            ci_lower=0, ci_upper=0, p_good=0, stability=0, scores=[]
        )

    mean    = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / max(n - 1, 1)
    std     = math.sqrt(variance)
    se      = std / math.sqrt(n)                  # Standard error of the mean

    t_crit  = _t_critical(n, confidence)
    margin  = t_crit * se

    p_good  = sum(1 for s in scores if s >= 7) / n

    # Stability: 1 - CV.  CV = std/mean. Clamped to [0, 1].
    cv = (std / mean) if mean > 0 else 0
    stability = max(0.0, 1.0 - cv)

    return QuestionStats(
        question=qr.question,
        n_trials=len(qr.trials),
        n_valid=n,
        mean=round(mean, 4),
        std=round(std, 4),
        min_score=min(scores),
        max_score=max(scores),
        ci_lower=round(max(0, mean - margin), 4),
        ci_upper=round(min(10, mean + margin), 4),
        p_good=round(p_good, 4),
        stability=round(stability, 4),
        scores=scores,
    )


def compute_overall_stats(question_stats: List[QuestionStats]) -> OverallStats:
    """Roll up per-question stats into a global summary."""
    means      = [qs.mean      for qs in question_stats if qs.n_valid > 0]
    p_goods    = [qs.p_good    for qs in question_stats if qs.n_valid > 0]
    stabilities= [qs.stability for qs in question_stats if qs.n_valid > 0]

    if not means:
        raise ValueError("No valid data to compute overall stats.")

    mean_of_means = sum(means) / len(means)
    overall_std   = math.sqrt(sum((m - mean_of_means)**2 for m in means) / len(means))

    weakest_idx   = means.index(min(means))
    strongest_idx = means.index(max(means))

    return OverallStats(
        n_questions=len(question_stats),
        mean_of_means=round(mean_of_means, 4),
        overall_std=round(overall_std, 4),
        min_question_avg=round(min(means), 4),
        max_question_avg=round(max(means), 4),
        avg_p_good=round(sum(p_goods) / len(p_goods), 4),
        avg_stability=round(sum(stabilities) / len(stabilities), 4),
        weakest_question=question_stats[weakest_idx].question[:80],
        strongest_question=question_stats[strongest_idx].question[:80],
    )


def analyse_and_save(results: List[QuestionResult]) -> tuple:
    """
    Full analysis pass: compute stats, print summary, save to JSON.

    Returns (list_of_question_stats, overall_stats).
    """
    print("\n" + "=" * 70)
    print("  STEP 4 — STATISTICAL ANALYSIS")
    print("=" * 70)

    q_stats = [compute_question_stats(qr) for qr in results]
    overall  = compute_overall_stats(q_stats)

    # Pretty-print per-question
    for qs in q_stats:
        print(f"\n  Q: {qs.question[:65]}…")
        print(f"     Mean={qs.mean:.2f}  Std={qs.std:.2f}  "
              f"CI=[{qs.ci_lower:.2f}, {qs.ci_upper:.2f}]  "
              f"P(good)={qs.p_good:.0%}  Stability={qs.stability:.2f}")

    # Overall summary
    print(f"\n{'─'*70}")
    print(f"  OVERALL MEAN SCORE : {overall.mean_of_means:.2f} / 10")
    print(f"  OVERALL STD        : {overall.overall_std:.2f}")
    print(f"  AVG P(score>=7)    : {overall.avg_p_good:.0%}")
    print(f"  AVG STABILITY      : {overall.avg_stability:.2f}")
    print(f"  WEAKEST QUESTION   : {overall.weakest_question[:60]}…")
    print(f"  STRONGEST QUESTION : {overall.strongest_question[:60]}…")

    # Save
    payload = {
        "overall": {
            "n_questions":       overall.n_questions,
            "mean_of_means":     overall.mean_of_means,
            "overall_std":       overall.overall_std,
            "avg_p_good":        overall.avg_p_good,
            "avg_stability":     overall.avg_stability,
            "weakest_question":  overall.weakest_question,
            "strongest_question":overall.strongest_question,
        },
        "per_question": [qs.to_dict() for qs in q_stats],
    }
    with open(STATS_FILE, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n  Stats saved → {STATS_FILE}")
    return q_stats, overall
