# Monte Carlo LLM Evaluation — Complete Project

A production-ready implementation of Monte Carlo simulation for evaluating
Large Language Model quality. Runs N stochastic trials per prompt, scores
each with an LLM judge, and produces statistical summaries, confidence
intervals, and diagnostic plots.

---

## Project Structure

```
monte_carlo_llm_eval/
├── config.py              # All settings (model, n_trials, dataset, paths)
├── llm_client.py          # Anthropic API wrapper with retry logic
├── scorer.py              # LLM-as-Judge scoring (0–10 scale)
├── monte_carlo.py         # Core simulation engine (runs N trials)
├── statistics_engine.py   # Mean, std, 95% CI, P(good), stability
├── visualizer.py          # Violin + CI + histogram plots (matplotlib)
├── reporter.py            # Markdown report generator
├── main.py                # Orchestrator — runs all 6 steps
└── demo_without_api.py    # Runs full pipeline with synthetic data
```

---

## 6-Step Pipeline

```
STEP 1  Setup         Load config, create output dirs
STEP 2  Sample        Run N trials per question
          2a. Task LLM → stochastic response
          2b. Judge LLM → numeric score (0–10)
STEP 3  Store         Persist raw results as JSON
STEP 4  Analyse       Compute mean, std, CI, P(good), stability
STEP 5  Visualise     Violin + CI + histogram plots
STEP 6  Report        Markdown evaluation report
```

---

## Quick Start

### Option A — Full run (requires API key)

```bash
pip install anthropic matplotlib
export ANTHROPIC_API_KEY="sk-ant-..."
python main.py
```

### Option B — Demo with synthetic data (no API key needed)

```bash
pip install matplotlib
python demo_without_api.py
```

### Option C — Reload previous results (skip API calls)

```bash
python main.py --reload-results
```

---

## Outputs

| File | Description |
|------|-------------|
| `results/raw_trial_results.json` | Every trial: question, response, score, latency |
| `results/statistical_summary.json` | Per-question and overall stats |
| `results/score_distributions.png` | 3-panel diagnostic plot |
| `results/mc_evaluation_report.md` | Human-readable Markdown report |

---

## Key Statistical Concepts

| Concept | What it tells you |
|---------|-------------------|
| **Mean score** | Average quality across N trials |
| **Std deviation** | How much quality varies (high = unreliable) |
| **95% CI** | Range where the TRUE mean very likely falls |
| **P(score ≥ 7)** | Probability of getting a "good" answer |
| **Stability index** | 1 – (std/mean); near 1 = consistent |

---

## Configuration (config.py)

| Setting | Default | Description |
|---------|---------|-------------|
| `N_TRIALS` | 30 | Trials per question. ≥30 for reliable stats |
| `TASK_TEMPERATURE` | 0.8 | Higher = more variance between trials |
| `TASK_MODEL` | claude-3-5-haiku | Model being evaluated |
| `JUDGE_MODEL` | claude-opus-4-5 | Stronger model used as judge |
| `CONFIDENCE_LEVEL` | 0.95 | For confidence interval calculation |

---

## Interpreting Results

- **Narrow violin** → Model is consistent (good stability)
- **Wide violin** → Model is unreliable — needs prompt tuning
- **Bimodal violin** → Model sometimes nails it, sometimes fails completely
- **Wide CI** → You need more trials (increase N_TRIALS)
- **P(good) < 50%** → Model is not fit for this task without improvement
