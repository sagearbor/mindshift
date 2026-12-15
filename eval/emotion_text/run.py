"""Run one prompt variant over a MELD split and write per-line probabilities.

  python -m eval.emotion_text.run <variant> <split: dev|test> <out_dir> [max_dialogues]

Variants: b1 (fusion harness prompt, 3 turns), a6 (same prompt, 6 turns), prod (production
live text-tone prompt + tone_label + mapping), win / win_rubric / win_rubric_fs (window
labelling), line_rubric (per-line with rubric), *_think (adaptive thinking).
Responses are cached on disk by sha256(model, tag, system, user); re-runs are free.
"""
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval.emotion_fusion import run_text_llm as h
from eval.emotion_text import prompts as P
from server import text_emotion as TE

MODEL = "claude-haiku-5-5"
LABELS = P.LABELS
MELD2SIX = {"anger": "anger", "disgust": "disgust", "fear": "fear", "joy": "happiness",
            "neutral": "neutral", "sadness": "sadness"}
CTX = 6       # earlier turns shown as context (per-line variants)


def load(csv_path, split):
    """-> {dialogue id: [turn dicts in order]}; label is None for surprise rows."""
    dias = {}
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            d, u = int(r["Dialogue_ID"]), int(r["Utterance_ID"])
            dias.setdefault(d, []).append({
                "id": f"dia{d}_utt{u}", "u": u, "speaker": r["Speaker"].strip(),
                "text": r["Utterance"].strip(), "label": MELD2SIX.get(r["Emotion"].strip().lower())})
    for d in dias:
        dias[d].sort(key=lambda t: t["u"])
    if split == "test":  # the fusion lane's 70% MELD-TEST dialogues
        keep = lambda d: int(hashlib.sha256(f"meld-probe:{d}".encode()).hexdigest(), 16) % 10 >= 3
        dias = {d: t for d, t in dias.items() if keep(d)}
    return dias


class Runner:
    def __init__(self, cache_dir, tag=""):
        from server.llm_client import LLMClient
        self.client = LLMClient(MODEL)
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.stats = {"hits": 0, "calls": 0, "latency_s": []}

    def call(self, system, user, max_tokens):
        key = hashlib.sha256(json.dumps([MODEL, self.tag, system, user]).encode()).hexdigest()
        path = self.cache / f"{key}.json"
        if path.exists():
            d = json.loads(path.read_text())
            self.stats["hits"] += 1
            self.stats["latency_s"].append(d.get("latency_s"))
            return d["response"]
        t0 = time.time()
        for attempt in range(3):
            try:
                raw = self.client.complete(system, user, temperature=0.0, max_tokens=max_tokens)
                break
            except Exception as e:  # noqa: BLE001 - report and retry, never fabricate
                if attempt == 2:
                    raise
                time.sleep(2 + 3 * attempt)
        dt = time.time() - t0
        path.write_text(json.dumps({"model": MODEL, "tag": self.tag, "user": user, "response": raw, "latency_s": dt}))
        self.stats["calls"] += 1
        self.stats["latency_s"].append(dt)
        return raw


def run_line(runner, dias, system, n_ctx):
    jobs = []
    for turns in dias.values():
        for k, t in enumerate(turns):
            if t["label"] is None:
                continue
            ctx = [f"{c['speaker']}: {c['text']}" for c in turns[max(0, k - n_ctx):k]]
            jobs.append((t["id"], h.user_prompt({"context": ctx, "text": f"{t['speaker']}: {t['text']}"})))

    def one(job):
        raw = runner.call(system, job[1], 80)
        return job[0], h.parse(raw), raw
    with ThreadPoolExecutor(8) as pool:
        return {i: {"probs": p, "raw": raw} for i, p, raw in pool.map(one, jobs)}


def run_prod(runner, dias):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "server"))
    from live_sessions import tone_label  # the server's own display-label rule
    jobs = []
    for turns in dias.values():
        for k, t in enumerate(turns):
            if t["label"] is None:
                continue
            ctx = [(c["speaker"], c["text"]) for c in turns[max(0, k - CTX):k]]
            jobs.append((t["id"], P.prod_user(ctx, t["speaker"], t["text"])))

    def one(job):
        raw = runner.call(P.PROD_SYSTEM, job[1], 200)
        tone, disp = None, None
        try:
            import re
            m = re.search(r"\{.*\}", raw, re.S)
            tone = json.loads(m.group(0)).get("tone")
        except Exception:  # noqa: BLE001
            tone = None
        if isinstance(tone, dict):
            disp = tone_label(tone)
        six = P.prod_label_to_six(disp)
        probs = [1.0 if lab == six else 0.0 for lab in LABELS]
        return job[0], {"probs": probs, "raw": raw, "display": disp, "parsed": isinstance(tone, dict)}
    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(one, jobs))


def run_window(runner, dias, system, per_turn_tokens=60, causal=False):
    """causal=True: one call per turn, earlier turns only (what a live session could do)."""
    jobs = []
    for turns in dias.values():
        n = len(turns)
        if causal:
            plan = [(max(0, k - CTX), k, k + 1) for k in range(n) if turns[k]["label"]]
        else:
            plan = TE.plan_windows(n)  # the server's own windowing
        for c, s, e in plan:
            ctx = [(k + 1, turns[k]["speaker"], turns[k]["text"]) for k in range(c, s)]
            win = [(k + 1, turns[k]["speaker"], turns[k]["text"]) for k in range(s, e)]
            jobs.append((turns, s, e, P.window_user(ctx, win)))

    def one(job):
        turns, s, e, user = job
        raw = runner.call(system, user, per_turn_tokens * (e - s) + 60)
        got = P.parse_window(raw)
        return [(turns[k]["id"], got.get(k + 1), raw if k == s else "") for k in range(s, e) if turns[k]["label"]]
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for rows in pool.map(one, jobs):
            for i, p, raw in rows:
                out[i] = {"probs": p, "raw": raw}
    return out, len(jobs)


def main():
    variant, split, out_dir = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    root = Path(out_dir)
    csv_path = {"dev": root / "data/meld_dev/dev_sent_emo.csv",
                "test": root.parent / "emotion-fusion/data/meld/test.csv"}[split]
    dias = load(csv_path, split)
    if limit:
        dias = dict(list(sorted(dias.items()))[:limit])
    think = variant.endswith("_think")
    base = variant[:-6] if think else variant
    if think:
        os.environ["MINDSHIFT_LLM_THINKING"] = "adaptive"
    runner = Runner(root / "cache", tag="think" if think else "")
    n_calls = None
    scale = 12 if think else 1  # room for thinking tokens inside max_tokens
    if base == "b1":
        out = run_line(runner, dias, h.SYSTEM, 3)
    elif base == "a6":
        out = run_line(runner, dias, h.SYSTEM, 6)
    elif base == "line_rubric":
        out = run_line(runner, dias, h.SYSTEM + P.RUBRIC, 6)
    elif base == "prod":
        out = run_prod(runner, dias)
    elif base in ("win", "win_rubric", "win_rubric_fs", "win_rubric_fs2", "causal_rubric_fs"):
        system = {"win": P.WINDOW_BASE, "win_rubric": P.WINDOW_RUBRIC, "win_rubric_fs": P.WINDOW_RUBRIC_FEWSHOT,
                  "win_rubric_fs2": P.WINDOW_RUBRIC_FEWSHOT2, "causal_rubric_fs": P.WINDOW_RUBRIC_FEWSHOT}[base]
        out, n_calls = run_window(runner, dias, system, per_turn_tokens=60 * scale, causal=base.startswith("causal"))
    else:
        raise SystemExit(f"unknown variant {variant}")
    gold = {t["id"]: (t["label"], d) for d, turns in dias.items() for t in turns if t["label"]}
    path = root / "runs" / f"{split}-{variant}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for i, (lab, d) in gold.items():
            r = out.get(i, {"probs": None, "raw": ""})
            f.write(json.dumps({"id": i, "dia": d, "gold": lab, **r}) + "\n")
    lat = [x for x in runner.stats["latency_s"] if x is not None]
    usage = dict(runner.client.usage_totals)
    usage.update(variant=variant, split=split, n_lines=len(gold), n_requests=n_calls or len(gold),
                 cache_hits=runner.stats["hits"], new_calls=runner.stats["calls"],
                 latency_mean_s=round(sum(lat) / len(lat), 3) if lat else None,
                 latency_p50_s=round(sorted(lat)[len(lat) // 2], 3) if lat else None,
                 latency_p90_s=round(sorted(lat)[int(len(lat) * 0.9)], 3) if lat else None,
                 unparsed=sum(1 for i in gold if out.get(i, {}).get("probs") is None))
    with open(str(path) + ".usage.jsonl", "a") as f:
        f.write(json.dumps(usage) + "\n")
    print(json.dumps(usage))


if __name__ == "__main__":
    main()
