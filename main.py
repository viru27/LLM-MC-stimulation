# =============================================================================
# main.py — Entry point: orchestrates the full Monte Carlo evaluation pipeline
# =============================================================================
#
# FULL PIPELINE:
#
#   STEP 1  ──  Setup        : Load config, create output dirs
#   STEP 2  ──  Sample       : Run N trials per question (monte_carlo.py)
#               ↓ for each trial:
#               2a. Call task LLM  →  stochastic response
#               2b. Call judge LLM →  numeric score
#   STEP 3  ──  Store        : Persist raw results to JSON
#   STEP 4  ──  Analyse      : Compute mean, std, CI, P(good), stability
#   STEP 5  ──  Visualise    : Plot violin + CI + histogram  (matplotlib)
#   STEP 6  ──  Report       : Write Markdown evaluation report
#
# Usage:
#   python main.py                     # Full run (hits the API)
#   python main.py --reload-results    # Reload from JSON, skip API calls
#   python main.py --dry-run           # Validate config without API calls
#
# Requirements:
#   pip install anthropic matplotlib

import sys
import os
import argparse

# ── Make sure our modules are importable ──────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from config import EVAL_DATASET, N_TRIALS, OUTPUT_DIR, RAW_RESULTS_FILE
from monte_carlo import run_monte_carlo, load_raw_results
from statistics_engine import analyse_and_save
from visualizer import plot_all
from reporter import generate_report


def parse_args():
    p = argparse.ArgumentParser(description="Monte Carlo LLM Evaluator")
    p.add_argument("--reload-results", action="store_true",
                   help="Load existing raw_trial_results.json instead of calling API")
    p.add_argument("--dry-run", action="store_true",
                   help="Print config and exit without calling API")
    p.add_argument("--n-trials", type=int, default=N_TRIALS,
                   help=f"Override N_TRIALS (default: {N_TRIALS})")
    return p.parse_args()


def main():
    args = parse_args()

    # ── STEP 1: Setup ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  MONTE CARLO LLM EVALUATION PIPELINE")
    print("=" * 70)
    print(f"  Dataset size   : {len(EVAL_DATASET)} questions")
    print(f"  Trials/question: {args.n_trials}")
    print(f"  Output dir     : {OUTPUT_DIR}/")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.dry_run:
        print("\n  [DRY RUN] Config looks good. Exiting.")
        return

    # ── STEP 2 & 3: Monte Carlo sampling + storage ────────────────────────────
    if args.reload_results:
        print(f"\n  [RELOAD] Loading results from {RAW_RESULTS_FILE} …")
        results = load_raw_results(RAW_RESULTS_FILE)
    else:
        results = run_monte_carlo(
            dataset=EVAL_DATASET,
            n_trials=args.n_trials,
        )

    # ── STEP 4: Statistical analysis ──────────────────────────────────────────
    q_stats, overall = analyse_and_save(results)

    # ── STEP 5: Visualisation ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STEP 5 — GENERATING PLOTS")
    print("=" * 70)
    plot_all(q_stats, overall)

    # ── STEP 6: Report ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  STEP 6 — GENERATING REPORT")
    print("=" * 70)
    generate_report(q_stats, overall)

    # ── Done ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  ALL DONE  🎉")
    print(f"  Raw data  →  {OUTPUT_DIR}/raw_trial_results.json")
    print(f"  Stats     →  {OUTPUT_DIR}/statistical_summary.json")
    print(f"  Plot      →  {OUTPUT_DIR}/score_distributions.png")
    print(f"  Report    →  {OUTPUT_DIR}/mc_evaluation_report.md")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
