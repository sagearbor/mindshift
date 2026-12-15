"""Print the DEV table for every run file present.  python -m eval.emotion_text.dev_table <out_dir> [split]"""
import glob
import json
import os
import sys

from eval.emotion_text import score as S

root, split = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "dev")
for path in sorted(x for x in glob.glob(f"{root}/runs/{split}-*.jsonl") if not x.endswith(".usage.jsonl")):
    rows = S.load_run(path)
    y = S.gold(rows)
    name = os.path.basename(path)[len(split) + 1:-6]
    line = [f"{name:16s} n={len(rows)}"]
    for t in ([1.0] if name == "prod" else S.GRID):
        p = S.preds(rows, t)
        line.append(f"t{t}: {S.accuracy(y, p):.3f}/{S.macro_f1(y, p):.3f}/neu{(p == S.NEU).mean():.2f}")
    print("  ".join(line))
    u = [json.loads(x) for x in open(path + ".usage.jsonl")]
    print("   usage:", {k: v for k, v in u[0].items() if k in ("input_tokens", "output_tokens", "n_requests", "latency_mean_s", "latency_p50_s", "unparsed", "new_calls")})
print("neutral share of gold:", float((y == S.NEU).mean()))
