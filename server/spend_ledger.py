"""Shared spend ledger for paid API calls made by offline tooling (replays,
tuning runs). One JSON file, file-locked so parallel agents/processes share
one budget; a call that would push the total past the cap is REFUSED before
it is made (SpendCapExceeded), never made-then-regretted.

File: $MINDSHIFT_SPEND_LEDGER (default <repo-main>/tmp/recordings/api-spend.json)
Cap:  $MINDSHIFT_SPEND_CAP_USD (default 5.00), also stored in the file; the
      LOWER of the two wins, so nobody can raise it by env alone.
Only used when MINDSHIFT_SPEND_LEDGER_ON=1 (the replay tooling sets it); the
production server never touches it.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

# Prices in USD (2026-10). Haiku 4.5: $1 / M input, $5 / M output.
# Deepgram nova-3 pre-recorded: ~$0.0043 / audio minute.
PRICES = {
    "haiku_in_per_tok": 1.0 / 1_000_000,
    "haiku_out_per_tok": 5.0 / 1_000_000,
    "deepgram_per_min": 0.0043,
}

# LLM list prices, USD per million tokens (input, output), matched by model-id
# prefix, first match wins (read 2026-12-15; same rows as
# scripts/usage_report.py LLM_PRICES). The third number is how many tokens the
# model counts per "4 characters" of text: the Claude 5 tokenizers count about
# 30% more than Haiku 4.5's for the same text.
LLM_PRICES: tuple[tuple[str, float, float, float], ...] = (
    ("claude-haiku-5", 0.10, 0.50, 1.3),
    ("claude-haiku-4-5", 1.00, 5.00, 1.0),
    ("claude-3-haiku", 0.25, 1.25, 1.0),
    ("claude-sonnet-5", 2.00, 10.00, 1.3),
    ("claude-sonnet-4", 3.00, 15.00, 1.0),
    ("claude-opus-5-5", 4.00, 20.00, 1.3),
    ("claude-opus-5", 5.00, 25.00, 1.3),
    ("claude-opus-4", 5.00, 25.00, 1.3),
)
# The model a call is priced at when the caller names none: the server's own
# default (llm_client.DEFAULT_MODEL), overridden by MINDSHIFT_MODEL.
FALLBACK_MODEL = "claude-haiku-4-5-20251001"


def llm_price(model: str | None = None) -> tuple[float, float, float]:
    """``(usd_per_input_token, usd_per_output_token, tokens_per_4_chars)`` for
    ``model`` (default: MINDSHIFT_MODEL, else the server default). A model
    with no row is priced at the most expensive row, so the cap errs towards
    refusing a call, never towards overspending."""
    model = (model or os.getenv("MINDSHIFT_MODEL") or FALLBACK_MODEL).strip()
    for prefix, usd_in, usd_out, scale in LLM_PRICES:
        if model.startswith(prefix):
            return usd_in / 1_000_000, usd_out / 1_000_000, scale
    return (max(r[1] for r in LLM_PRICES) / 1_000_000,
            max(r[2] for r in LLM_PRICES) / 1_000_000,
            max(r[3] for r in LLM_PRICES))
DEFAULT_CAP = 5.0


class SpendCapExceeded(RuntimeError):
    pass


def enabled() -> bool:
    return os.getenv("MINDSHIFT_SPEND_LEDGER_ON", "").strip() == "1"


def ledger_path() -> Path:
    env = os.getenv("MINDSHIFT_SPEND_LEDGER")
    if env:
        return Path(env)
    return Path("/Users/sagearbor/projects/githubs/mindshift/tmp/recordings/api-spend.json")


@contextmanager
def _locked():
    p = ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    lock = p.with_suffix(".lock")
    with open(lock, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            data = json.loads(p.read_text()) if p.exists() else {"cap_usd": DEFAULT_CAP, "total_usd": 0.0, "calls": []}
            yield data
            p.write_text(json.dumps(data, indent=1))
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _cap(data: dict) -> float:
    env = os.getenv("MINDSHIFT_SPEND_CAP_USD")
    caps = [float(data.get("cap_usd", DEFAULT_CAP))]
    if env:
        caps.append(float(env))
    return min(caps)


def reserve(service: str, est_usd: float, item: str = "") -> None:
    """Refuse (raise) if est_usd would exceed the cap. No-op when disabled."""
    if not enabled():
        return
    with _locked() as data:
        if data["total_usd"] + est_usd > _cap(data):
            raise SpendCapExceeded(
                f"{service}: est ${est_usd:.4f} would exceed cap ${_cap(data):.2f} "
                f"(spent ${data['total_usd']:.4f})")


def record(service: str, usd: float, item: str = "", **meta) -> None:
    if not enabled():
        return
    with _locked() as data:
        data["total_usd"] = round(data["total_usd"] + usd, 6)
        data["calls"].append({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "service": service,
                              "usd": round(usd, 6), "item": item, **meta})


def llm_cost(system: str, user: str, out_text: str = "", max_tokens: int = 0,
             model: str | None = None) -> float:
    """Estimated USD for one call at ``model``'s list price (see
    :func:`llm_price`). Text is counted at ~4 characters per token, scaled by
    the model's tokenizer; ``max_tokens`` is already a token count."""
    usd_in, usd_out, scale = llm_price(model)
    tin = (len(system) + len(user)) / 4.0 * scale
    tout = (len(out_text) / 4.0 * scale) if out_text else max_tokens
    return tin * usd_in + tout * usd_out


def deepgram_cost(n_bytes_pcm16_16k: int) -> float:
    minutes = n_bytes_pcm16_16k / (16000 * 2) / 60.0
    return minutes * PRICES["deepgram_per_min"]
