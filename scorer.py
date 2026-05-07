# =============================================================================
# scorer.py — LLM-as-Judge scoring engine
# =============================================================================
# STEP 2 OF THE PIPELINE: Turning a model response into a numeric score.
#
# We use a second, stronger model as the judge. This is the standard industry
# approach (used by LMSYS Chatbot Arena, MT-Bench, etc.).
#
# Score scale: 0–10
#   0–3  : Wrong / Irrelevant
#   4–6  : Partially correct
#   7–9  : Mostly correct
#   10   : Perfect
#
# Why LLM-as-Judge?
#   Open-ended answers cannot be scored with exact string match.
#   A judge model understands semantic equivalence.

import re
from llm_client import call_llm
from config import JUDGE_MODEL, JUDGE_TEMPERATURE


# ── Judge prompt template ─────────────────────────────────────────────────────
JUDGE_PROMPT_TEMPLATE = """You are a strict but fair evaluation judge.

Your task: Score the CANDIDATE ANSWER against the REFERENCE ANSWER on a scale of 0 to 10.

QUESTION:
{question}

REFERENCE ANSWER:
{reference_answer}

CANDIDATE ANSWER:
{candidate_answer}

Scoring rubric:
  10  = Completely correct, fully covers all key points, no errors.
  7-9 = Mostly correct, minor omissions or slight inaccuracies.
  4-6 = Partially correct, captures some key ideas but misses others.
  1-3 = Largely wrong or irrelevant, only superficial resemblance.
  0   = Completely wrong, off-topic, or harmful.

Instructions:
1. Think step-by-step about accuracy, completeness, and relevance.
2. On the LAST line of your response, write ONLY:  SCORE: <integer 0-10>
   Example:  SCORE: 8
"""


def score_response(
    question: str,
    reference_answer: str,
    candidate_answer: str,
) -> float:
    """
    Use the judge LLM to score a candidate answer.

    Returns
    -------
    float in [0, 10], or -1.0 if parsing fails.
    """
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        reference_answer=reference_answer,
        candidate_answer=candidate_answer,
    )

    judge_output = call_llm(
        prompt=prompt,
        model=JUDGE_MODEL,
        temperature=JUDGE_TEMPERATURE,
        max_tokens=512,
        system="You are a precise evaluation judge. Always end with 'SCORE: <0-10>'.",
    )

    return _parse_score(judge_output)


def _parse_score(judge_output: str) -> float:
    """
    Extract the integer score from the last line of the judge's response.

    Looks for the pattern  SCORE: <digits>  anywhere in the text (case-insensitive).
    Falls back to -1.0 if no match is found.
    """
    match = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judge_output, re.IGNORECASE)
    if match:
        raw = float(match.group(1))
        return max(0.0, min(10.0, raw))    # Clamp to [0, 10]

    # Could not parse — log and return sentinel
    print(f"  [WARN] Could not parse score from judge output:\n{judge_output[:200]}")
    return -1.0
