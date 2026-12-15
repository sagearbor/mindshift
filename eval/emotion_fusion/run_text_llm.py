"""Text-only emotion probabilities from an LLM (transcript only, no audio).

Input jsonl rows: {"id", "context": [str, ...] (earlier turns, may be empty), "text"}.
Output jsonl rows: {"id", "probs": [6 floats in LABELS order] | null, "raw"}.
Every response is cached on disk by sha256(model, system, user), so re-runs are free.
Token usage (for the spend report) is appended to <out>.usage.json.

usage (from repo root, ANTHROPIC_API_KEY in env):
  python -m eval.emotion_fusion.run_text_llm <model> <in.jsonl> <out.jsonl> <cache_dir> [max_rows]
"""
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from server.llm_client import LLMClient

LABELS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness"]

SYSTEM = (
    "You label the emotion a speaker is expressing in ONE spoken utterance, using only the words "
    "(you cannot hear the voice). Labels: anger, disgust, fear, happiness, neutral, sadness. "
    "Most everyday utterances are neutral; only move weight off neutral when the words give a reason. "
    "Reply with ONLY a JSON object giving an integer percentage for every label, summing to 100, e.g. "
    '{"anger":5,"disgust":0,"fear":0,"happiness":10,"neutral":80,"sadness":5}. No other text.'
)


def user_prompt(row):
    lines = []
    if row.get("context"):
        lines.append("Earlier turns (context only):")
        lines += [f"- {c}" for c in row["context"]]
    lines.append(f"Utterance to label: {row['text']}")
    return "\n".join(lines)


def parse(raw):
    m = re.search(r"\{[^{}]*\}", raw or "")
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        v = [max(0.0, float(d.get(k, 0))) for k in LABELS]
    except (ValueError, TypeError):
        return None
    s = sum(v)
    return [x / s for x in v] if s > 0 else None


def main():
    model, inp, outp, cache_dir = sys.argv[1:5]
    limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(inp) if line.strip()][:limit]
    client = LLMClient(model)
    stats = {"hits": 0, "calls": 0, "unparsed": 0}

    def one(row):
        user = user_prompt(row)
        key = hashlib.sha256(json.dumps([model, SYSTEM, user]).encode()).hexdigest()
        path = cache / f"{key}.json"
        if path.exists():
            raw = json.loads(path.read_text())["response"]
            stats["hits"] += 1
        else:
            raw = client.complete(SYSTEM, user, temperature=0.0, max_tokens=80)
            path.write_text(json.dumps({"model": model, "user": user, "response": raw}))
            stats["calls"] += 1
        probs = parse(raw)
        if probs is None:
            stats["unparsed"] += 1
        return {"id": row["id"], "probs": probs, "raw": raw}

    with ThreadPoolExecutor(6) as pool:
        out = list(pool.map(one, rows))
    with open(outp, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    usage = dict(client.usage_totals)
    usage.update(stats, model=model, n=len(rows))
    with open(outp + ".usage.json", "a") as f:
        f.write(json.dumps(usage) + "\n")
    print(json.dumps(usage))


if __name__ == "__main__":
    main()
