# =============================================================================
# monte_carlo.py — Core Monte Carlo simulation engine
# =============================================================================
# STEP 3 OF THE PIPELINE: Running N trials and collecting score distributions.
#
# What happens in each trial:
#   1. Send the question to the task LLM  →  get a stochastic response
#   2. Send (question, reference, response) to the judge LLM  →  get a score
#   3. Record the (response, score) pair
#
# After N trials we have a DISTRIBUTION of scores, not just one number.
# That distribution is what makes the simulation "Monte Carlo".

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any

from llm_client import call_llm
from scorer import score_response
from config import (
    TASK_MODEL, TASK_TEMPERATURE,
    N_TRIALS, RAW_RESULTS_FILE, OUTPUT_DIR
)


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class Trial:
    """One single run of: generate → judge → score."""
    trial_index:      int
    question:         str
    response:         str
    score:            float
    latency_seconds:  float


@dataclass
class QuestionResult:
    """All N trials for one question, with metadata."""
    question:         str
    reference_answer: str
    trials:           List[Trial] = field(default_factory=list)

    @property
    def valid_scores(self) -> List[float]:
        """Filter out failed-parse sentinels (-1)."""
        return [t.score for t in self.trials if t.score >= 0]

    @property
    def scores(self) -> List[float]:
        return self.valid_scores


# ── Main MC runner ─────────────────────────────────────────────────────────────

def run_monte_carlo(
    dataset: List[Dict[str, str]],
    n_trials: int = N_TRIALS,
    pause_between_calls: float = 0.5,
) -> List[QuestionResult]:
    """
    Run the full Monte Carlo simulation over every question in `dataset`.

    Parameters
    ----------
    dataset              : List of {"question": ..., "reference_answer": ...}
    n_trials             : How many independent trials per question
    pause_between_calls  : Seconds to sleep between API calls (rate-limit guard)

    Returns
    -------
    List[QuestionResult]  — one entry per question, each holding N trials.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_results: List[QuestionResult] = []

    total_questions = len(dataset)
    total_api_calls = total_questions * n_trials * 2   # 1 task + 1 judge per trial

    print("=" * 70)
    print("  MONTE CARLO LLM EVALUATION — Starting")
    print(f"  Questions: {total_questions}  |  Trials/question: {n_trials}")
    print(f"  Total API calls (estimated): {total_api_calls}")
    print("=" * 70)

    for q_idx, item in enumerate(dataset, 1):
        question         = item["question"]
        reference_answer = item["reference_answer"]

        print(f"\n[Q {q_idx}/{total_questions}] {question[:60]}…")
        print(f"  Running {n_trials} trials…")

        q_result = QuestionResult(question=question, reference_answer=reference_answer)

        for trial_idx in range(1, n_trials + 1):
            t_start = time.perf_counter()

            # ── STEP A: Generate a response from the task model ────────────────
            response = call_llm(
                prompt=question,
                model=TASK_MODEL,
                temperature=TASK_TEMPERATURE,
            )

            # ── STEP B: Judge the response ─────────────────────────────────────
            score = score_response(
                question=question,
                reference_answer=reference_answer,
                candidate_answer=response,
            )

            latency = time.perf_counter() - t_start

            trial = Trial(
                trial_index=trial_idx,
                question=question,
                response=response,
                score=score,
                latency_seconds=round(latency, 3),
            )
            q_result.trials.append(trial)

            # Live progress indicator
            bar = "#" * trial_idx + "." * (n_trials - trial_idx)
            print(f"  [{bar}] trial {trial_idx:02d} → score={score:.1f}  ({latency:.1f}s)")

            # Polite pause to avoid hitting rate limits
            if trial_idx < n_trials:
                time.sleep(pause_between_calls)

        valid = q_result.valid_scores
        if valid:
            avg = sum(valid) / len(valid)
            print(f"  → Mean score for this question: {avg:.2f}/10  (n={len(valid)})")

        all_results.append(q_result)

    # Persist raw results so you can re-analyse without re-running
    _save_raw_results(all_results)
    return all_results


def _save_raw_results(results: List[QuestionResult]) -> None:
    """Serialise all results to JSON for later analysis."""
    payload = []
    for qr in results:
        payload.append({
            "question":         qr.question,
            "reference_answer": qr.reference_answer,
            "trials": [asdict(t) for t in qr.trials],
        })

    with open(RAW_RESULTS_FILE, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\n  Raw results saved → {RAW_RESULTS_FILE}")


def load_raw_results(path: str = RAW_RESULTS_FILE) -> List[QuestionResult]:
    """
    Reload previously saved results from disk.
    Lets you re-run statistics/plots without hitting the API again.
    """
    with open(path) as f:
        payload = json.load(f)

    results = []
    for item in payload:
        qr = QuestionResult(
            question=item["question"],
            reference_answer=item["reference_answer"],
        )
        for t in item["trials"]:
            qr.trials.append(Trial(**t))
        results.append(qr)

    return results
