# =============================================================================
# llm_client.py — Thin wrapper around the Anthropic API
# =============================================================================
# STEP 1 OF THE PIPELINE: Being able to call an LLM reliably.
#
# Why a wrapper?
#   - Centralises retry logic (transient API errors are common)
#   - Makes it trivial to swap in OpenAI / Gemini later
#   - Keeps calling code clean

import time
import anthropic # # type: ignore[import-untyped]
from config import ANTHROPIC_API_KEY


# Initialise the client once at module load time
_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)


def call_llm(
    prompt: str,
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    system: str = "You are a helpful, accurate assistant.",
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> str:
    """
    Send a single prompt to the LLM and return the text response.

    Parameters
    ----------
    prompt        : The user message to send.
    model         : Model identifier (e.g. 'claude-3-5-haiku-20241022').
    temperature   : Sampling temperature. 0 = deterministic, 1 = creative.
    max_tokens    : Maximum tokens in the response.
    system        : System-level instruction prepended to every conversation.
    max_retries   : How many times to retry on transient failure.
    retry_delay   : Seconds to wait between retries.

    Returns
    -------
    str  : The model's response text, stripped of leading/trailing whitespace.

    Raises
    ------
    RuntimeError if all retries are exhausted.
    """
    for attempt in range(1, max_retries + 1):
        try:
            message = _client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                messages=[{"role": "user", "content": prompt}],
            )
            # The API returns a list of content blocks; we want the first text block.
            return message.content[0].text.strip()

        except anthropic.RateLimitError:
            wait = retry_delay * attempt          # Exponential-ish back-off
            print(f"  [RateLimit] Waiting {wait}s before retry {attempt}/{max_retries}…")
            time.sleep(wait)

        except anthropic.APIStatusError as e:
            # 5xx errors are transient; 4xx (except 429) are programming errors.
            if e.status_code >= 500:
                print(f"  [ServerError {e.status_code}] Retry {attempt}/{max_retries}…")
                time.sleep(retry_delay)
            else:
                raise   # 4xx is a bug in our code — surface it immediately

    raise RuntimeError(f"LLM call failed after {max_retries} retries.")
