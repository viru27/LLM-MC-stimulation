# =============================================================================
# config.py — Central configuration for Monte Carlo LLM Evaluation
# =============================================================================
# All tuneable knobs live here. Change these to adapt to your task.

import os

# ── API ──────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "your-api-key-here")

# ── Model settings ────────────────────────────────────────────────────────────
TASK_MODEL   = "claude-3-5-haiku-20241022"   # The model being evaluated
JUDGE_MODEL  = "claude-opus-4-5"             # Stronger model used as judge

# Temperature > 0 makes outputs stochastic (required for MC to make sense)
TASK_TEMPERATURE  = 0.8
JUDGE_TEMPERATURE = 0.0   # Judge should be deterministic

# ── Monte Carlo settings ──────────────────────────────────────────────────────
N_TRIALS          = 30    # Number of times each prompt is run  (>=30 for stats)
CONFIDENCE_LEVEL  = 0.95  # For confidence-interval calculation
RANDOM_SEED       = 42    # Reproducibility seed for numpy operations

# ── Evaluation dataset ────────────────────────────────────────────────────────
# Each entry: {"question": ..., "reference_answer": ...}
EVAL_DATASET = [
    {
        "question": "What is the capital of France?",
        "reference_answer": "Paris"
    },
    {
        "question": "Explain what a transformer neural network is in 2 sentences.",
        "reference_answer": (
            "A transformer is a deep learning architecture that uses self-attention "
            "mechanisms to process sequential data in parallel. It is the foundation "
            "of modern large language models like GPT and BERT."
        )
    },
    {
        "question": "What are the three laws of thermodynamics?",
        "reference_answer": (
            "1st: Energy cannot be created or destroyed. "
            "2nd: Entropy of an isolated system always increases. "
            "3rd: Entropy approaches a constant as temperature approaches absolute zero."
        )
    },
    {
        "question": "Write a Python function to reverse a string.",
        "reference_answer": "def reverse_string(s): return s[::-1]"
    },
    {
        "question": "What causes a solar eclipse?",
        "reference_answer": (
            "A solar eclipse occurs when the Moon passes between the Earth and the Sun, "
            "blocking sunlight from reaching Earth."
        )
    },
]

# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUT_DIR        = "results"
RAW_RESULTS_FILE  = f"{OUTPUT_DIR}/raw_trial_results.json"
STATS_FILE        = f"{OUTPUT_DIR}/statistical_summary.json"
REPORT_FILE       = f"{OUTPUT_DIR}/mc_evaluation_report.md"
PLOT_FILE         = f"{OUTPUT_DIR}/score_distributions.png"
