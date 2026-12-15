"""TEST analysis for the transcript-emotion study -> analysis.json.

  python -m eval.emotion_text.analyze <out_dir> <chosen variant> <threshold>
"""
import glob
import json
import os
import sys

import numpy as np

from eval.emotion_text import score as S

PRICE_IN, PRICE_OUT = 0.10, 0.50  # claude-haiku-5-5, USD per million tokens (prompts <= 100K)


def cost(u):
    return (u["input_tokens"] * PRICE_IN + u["output_tokens"] * PRICE_OUT) / 1e6


def main():
    root, variant, t = sys.argv[1], sys.argv[2], float(sys.argv[3])
    fusion = os.path.join(os.path.dirname(root.rstrip("/")), "emotion-fusion")
    new = S.load_run(f"{root}/runs/test-{variant}.jsonl")
    prod = {r["id"]: r for r in S.load_run(f"{root}/runs/test-prod.jsonl")}
    b1 = {json.loads(x)["id"]: json.loads(x) for x in open(f"{fusion}/text/meld-h55.jsonl")}
    ids = [r["id"] for r in new]
    assert all(i in b1 and i in prod for i in ids), "paired sets differ"
    y = S.gold(new)
    dia = np.array([r["dia"] for r in new])
    systems = {
        "always_neutral": np.full(len(y), S.NEU),
        "production_prompt": np.array([S.decide(prod[i]["probs"]) for i in ids]),
        "harness_prompt": np.array([int(np.argmax(b1[i]["probs"])) for i in ids]),  # plain argmax, as the fusion lane scored it
        "new": S.preds(new, t),
    }
    diagnostics = {  # labelled post-hoc in the report; not used for any choice
        "harness_prompt_dev_threshold_0.5": np.array([S.decide(b1[i]["probs"], 0.5) for i in ids]),
        "new_argmax": S.preds(new, 1.0),
    }
    out = {"n": int(len(y)), "n_dialogues": int(len(np.unique(dia))), "variant": variant, "threshold": t,
           "labels": S.LABELS, "gold_counts": {lab: int((y == k).sum()) for k, lab in enumerate(S.LABELS)},
           "systems": {}, "paired": {}, "diagnostics": {}}
    for name, p in {**systems, **diagnostics}.items():
        lo, hi = S.dialogue_bootstrap(dia, lambda idx: (S.accuracy(y[idx], p[idx]), S.macro_f1(y[idx], p[idx])))
        rec = {"accuracy": S.accuracy(y, p), "accuracy_ci": [float(lo[0]), float(hi[0])],
               "macro_f1": S.macro_f1(y, p), "macro_f1_ci": [float(lo[1]), float(hi[1])],
               "neutral_rate": float((p == S.NEU).mean()),
               "recall": {k: v[0] for k, v in S.recall_per_label(y, p).items()},
               "confusion": S.confusion(y, p).tolist()}
        (out["systems"] if name in systems else out["diagnostics"])[name] = rec
    for base in ("harness_prompt", "production_prompt", "always_neutral"):
        a, b = systems["new"], systems[base]
        lo, hi = S.dialogue_bootstrap(dia, lambda idx: (
            S.accuracy(y[idx], a[idx]) - S.accuracy(y[idx], b[idx]),
            S.macro_f1(y[idx], a[idx]) - S.macro_f1(y[idx], b[idx])))
        out["paired"][f"new_minus_{base}"] = {
            "accuracy_diff": S.accuracy(y, a) - S.accuracy(y, b), "accuracy_diff_ci": [float(lo[0]), float(hi[0])],
            "macro_f1_diff": S.macro_f1(y, a) - S.macro_f1(y, b), "macro_f1_diff_ci": [float(lo[1]), float(hi[1])],
            "new_right_base_wrong": int(((a == y) & (b != y)).sum()),
            "base_right_new_wrong": int(((a != y) & (b == y)).sum())}
    # DEV table
    dev = {}
    for path in sorted(x for x in glob.glob(f"{root}/runs/dev-*.jsonl") if not x.endswith(".usage.jsonl")):
        rows = S.load_run(path)
        yd = S.gold(rows)
        name = os.path.basename(path)[4:-6]
        dev[name] = {"n": len(rows), "by_threshold": {
            str(tt): [S.accuracy(yd, S.preds(rows, tt)), S.macro_f1(yd, S.preds(rows, tt))]
            for tt in ([1.0] if name == "prod" else S.GRID)}}
    out["dev"] = dev
    out["dev_neutral_share"] = float((S.gold(S.load_run(f"{root}/runs/dev-b1.jsonl")) == S.NEU).mean())
    # thinking: same DEV dialogues with and without
    tk = S.load_run(f"{root}/runs/dev-win_rubric_fs_think.jsonl")
    keep = {r["id"] for r in tk}
    nt = [r for r in S.load_run(f"{root}/runs/dev-win_rubric_fs.jsonl") if r["id"] in keep]
    out["thinking_sample"] = {"n": len(tk), **{k: {str(tt): [S.accuracy(S.gold(r), S.preds(r, tt)), S.macro_f1(S.gold(r), S.preds(r, tt))]
                                                  for tt in (t, 1.0)} for k, r in (("off", nt), ("adaptive", tk))}}
    # usage / cost / latency
    usage, total = {}, 0.0
    for path in sorted(glob.glob(f"{root}/runs/*.usage.jsonl")):
        name = os.path.basename(path)[:-len(".jsonl.usage.jsonl")]
        for line in open(path):
            u = json.loads(line)
            total += cost(u)
            if u["new_calls"] and (name not in usage or u["n_lines"] > usage[name]["n_lines"]):
                full = u["cache_hits"] <= 0.1 * u["n_requests"]
                usage[name] = {"n_lines": u["n_lines"], "n_requests": u["n_requests"],
                               "input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"],
                               "usd": cost(u), "mostly_uncached": full,
                               "usd_per_1000_turns": 1000 * cost(u) / u["n_lines"] if full else None,
                               "latency_mean_s_per_request": u["latency_mean_s"],
                               "latency_p90_s_per_request": u["latency_p90_s"],
                               "latency_s_per_turn": u["latency_mean_s"] * u["n_requests"] / u["n_lines"]}
    out["usage"] = usage
    out["api_spend_usd"] = round(total, 3)
    json.dump(out, open(f"{root}/analysis.json", "w"), indent=1)
    for k, v in out["systems"].items():
        print(f"{k:20s} acc {v['accuracy']:.4f} [{v['accuracy_ci'][0]:.3f},{v['accuracy_ci'][1]:.3f}]  F1 {v['macro_f1']:.4f} neu {v['neutral_rate']:.2f}  recall", {a: round(b, 2) for a, b in v["recall"].items()})
    for k, v in out["diagnostics"].items():
        print(f"diag {k:30s} acc {v['accuracy']:.4f} F1 {v['macro_f1']:.4f}")
    print(json.dumps(out["paired"], indent=1))
    print("thinking", out["thinking_sample"], "spend", out["api_spend_usd"])
    for k, v in usage.items():
        print(k, v)


if __name__ == "__main__":
    main()
