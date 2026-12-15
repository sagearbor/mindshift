#!/usr/bin/env python3
"""Second, blind grader for coach_prompt_eval.py arms (overnight 2026-12-15).

The first grader of the coach prompt comparison saw every candidate line in
one pooled sheet and graded alone. This tool lets an independent reader grade
the same frozen moments without knowing which arm wrote which line:

    blind    write a context-only sheet (decide "was a line wanted?" first),
             then an A/B sheet per moment (arm order shuffled, fixed seed; no
             arm name, importance, heard flag or earlier grade), and a key
             file that only ``score`` reads.
    score    join the reader's grades to the arms through the key; apply the
             harness's own speak gate (the ``heard`` flag each gen record
             already carries) by script; paired session-cluster bootstrap.
    compare  agreement with the first grader (percent, Cohen's kappa) and the
             list of moments where the two disagree.

Grades file, one per line (``#`` comments allowed):
    N <moment no> y|o|n <why>      y line clearly wanted, o optional, n silence right
    L <moment no> A|B G|M|B <why>  good / half / bad line (never for "(silence)")

Score per moment and arm (rubric file is written before any line is read):
    silence: need n -> 1, o -> 0.5, y -> 0
    line:    need n -> 0 (0.5 if the line is G); otherwise G 1, M 0.5, B 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import coach_prompt_eval as e  # noqa: E402

OUT = Path(os.environ.get("COACH_PROMPT_REGRADE_DIR") or (e.OUT.parent / "coach-prompt-regrade"))
SEED = 20261216


def _gens(arms: list[str], split: str) -> dict[str, dict]:
    return {a: {r["id"]: r for r in json.loads((e.OUT / f"gen-{a}-{split}.json").read_text())["records"]}
            for a in arms}


def cmd_blind(a) -> None:
    arms = a.arms.split(",")
    assert len(arms) == 2
    items = e.load_eval_items(a.split)
    gens = _gens(arms, a.split)
    rng = random.Random(f"{SEED}-{a.split}")
    order = list(items)
    rng.shuffle(order)
    OUT.mkdir(parents=True, exist_ok=True)
    key, ctx, ab = {}, [], []
    for n, m in enumerate(order, 1):
        pair = list(arms)
        rng.shuffle(pair)
        key[str(n)] = {"id": m["id"], "A": pair[0], "B": pair[1]}
        head = f"### {n}"
        view = e._view(m)
        ctx += [head, view, ""]
        ab += [head, view]
        for slot, arm in zip("AB", pair):
            ab.append(f"     {slot}: {gens[arm][m['id']]['line'].strip() or '(silence)'}")
        ab.append("")
    (OUT / f"key-{a.split}.json").write_text(json.dumps({"arms": arms, "key": key}, indent=1))
    (OUT / f"blind-context-{a.split}.txt").write_text("\n".join(ctx))
    (OUT / f"blind-ab-{a.split}.txt").write_text("\n".join(ab))
    print(f"{len(order)} moments -> {OUT}/blind-context-{a.split}.txt, blind-ab-{a.split}.txt")


def read_grades(path: Path) -> dict:
    g = {"need": {}, "why_need": {}, "line": {}, "why_line": {}}
    for raw in path.read_text().splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        p = raw.split(None, 4)
        if p[0] == "N":
            p = raw.split(None, 3)
            assert p[2] in ("y", "o", "n"), raw
            g["need"][p[1]] = p[2]
            g["why_need"][p[1]] = p[3] if len(p) > 3 else ""
        else:
            assert p[0] == "L" and p[2] in ("A", "B") and p[3] in ("G", "M", "B"), raw
            g["line"][f"{p[1]}{p[2]}"] = p[3]
            g["why_line"][f"{p[1]}{p[2]}"] = p[4] if len(p) > 4 else ""
    return g


def moment_score(need: str, line: str, grade: str | None) -> float:
    if not line:
        return {"n": 1.0, "o": 0.5, "y": 0.0}[need]
    if need == "n":
        return 0.5 if grade == "G" else 0.0
    return {"G": 1.0, "M": 0.5, "B": 0.0}[grade]


def _boot(by: dict[str, list[float]], B: int = 10000) -> list[float]:
    rng = random.Random(SEED)
    keys = sorted(by)
    means = []
    for _ in range(B):
        v = [x for k in (rng.choice(keys) for _ in keys) for x in by[k]]
        means.append(sum(v) / len(v))
    means.sort()
    return [round(means[int(0.025 * B)], 3), round(means[int(0.975 * B) - 1], 3)]


def build_rows(split: str, grades_path: Path) -> dict:
    k = json.loads((OUT / f"key-{split}.json").read_text())
    arms, key = k["arms"], k["key"]
    gens = _gens(arms, split)
    g = read_grades(grades_path)
    meta = {m["id"]: m for m in json.loads(e.MANIFEST.read_text())["items"]}
    rows = {sc: {arm: [] for arm in arms} for sc in ("heard", "shown")}
    for n, kk in sorted(key.items(), key=lambda x: int(x[0])):
        need = g["need"][n]
        for slot in "AB":
            arm = kk[slot]
            rec = gens[arm][kk["id"]]
            for sc in ("heard", "shown"):
                line = rec["line"].strip() if (sc == "shown" or rec["heard"]) else ""
                grade = g["line"].get(n + slot) if line else None
                if line and grade is None:
                    raise SystemExit(f"ungraded line: moment {n}{slot}")
                rows[sc][arm].append({
                    "n": n, "id": kk["id"], "item": meta[kk["id"]]["item"], "stratum": meta[kk["id"]]["stratum"],
                    "need": need, "why_need": g["why_need"][n], "line": line, "grade": grade,
                    "why_line": g["why_line"].get(n + slot, "") if line else "",
                    "score": moment_score(need, line, grade)})
    return {"arms": arms, "rows": rows}


def summarize(rows: list[dict]) -> dict:
    by: dict[str, list[float]] = {}
    for r in rows:
        by.setdefault(r["item"], []).append(r["score"])
    lines = [r for r in rows if r["line"]]
    return {"n": len(rows), "quality": round(sum(r["score"] for r in rows) / len(rows), 4), "ci95": _boot(by),
            "lines": len(lines), "good": sum(r["grade"] == "G" for r in lines),
            "half": sum(r["grade"] == "M" for r in lines), "bad": sum(r["grade"] == "B" for r in lines),
            "line_where_silence_right": sum(r["need"] == "n" for r in lines),
            "silent_where_line_clearly_wanted": sum(1 for r in rows if not r["line"] and r["need"] == "y")}


def paired(new: list[dict], base: list[dict]) -> dict:
    by: dict[str, list[float]] = {}
    for x, y in zip(new, base):
        assert x["id"] == y["id"]
        by.setdefault(x["item"], []).append(x["score"] - y["score"])
    d = [v for vs in by.values() for v in vs]
    flat = {str(i): [v] for i, v in enumerate(d)}
    return {"delta": round(sum(d) / len(d), 4), "ci95_session_cluster": _boot(by), "ci95_moment": _boot(flat),
            "win": sum(v > 0 for v in d), "tie": sum(v == 0 for v in d), "loss": sum(v < 0 for v in d)}


def cmd_score(a) -> None:
    b = build_rows(a.split, Path(a.grades))
    base = a.baseline
    new = next(x for x in b["arms"] if x != base)
    res = {"split": a.split, "baseline": base, "new": new, "scopes": {}}
    for sc in ("heard", "shown"):
        res["scopes"][sc] = {base: summarize(b["rows"][sc][base]), new: summarize(b["rows"][sc][new]),
                             "paired_new_minus_baseline": paired(b["rows"][sc][new], b["rows"][sc][base]),
                             "rows": b["rows"][sc]}
        s = res["scopes"][sc]
        p = s["paired_new_minus_baseline"]
        print(f"{sc:5} {base} {s[base]['quality']:.3f} {s[base]['ci95']} | {new} {s[new]['quality']:.3f} "
              f"{s[new]['ci95']} | d={p['delta']:+.3f} cluster{p['ci95_session_cluster']} moment{p['ci95_moment']} "
              f"W/T/L {p['win']}/{p['tie']}/{p['loss']}")
    (OUT / f"score2-{a.split}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


def kappa(x: list, y: list) -> float | None:
    n = len(x)
    cats = sorted(set(x) | set(y), key=str)
    po = sum(i == j for i, j in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def cmd_compare(a) -> None:
    mine = json.loads((OUT / f"score2-{a.split}.json").read_text())
    first = json.loads((e.OUT / f"score-{a.split}.json").read_text())
    out = {"split": a.split, "scopes": {}}
    for sc in ("heard", "shown"):
        xs, ys, dis = [], [], []
        for arm in (mine["baseline"], mine["new"]):
            f = {r["id"]: r for r in first["arms"][arm][sc]["rows"]}
            for r in mine["scopes"][sc]["rows"][arm]:
                o = f[r["id"]]
                xs.append(r["score"])
                ys.append(o["score"])
                if r["score"] != o["score"]:
                    dis.append({"n": r["n"], "id": r["id"], "arm": arm, "line": r["line"] or "(silence)",
                                "second": {"need": r["need"], "grade": r["grade"], "score": r["score"],
                                           "why": (r["why_need"] + " | " + r["why_line"]).strip(" |")},
                                "first": {"need": o["need"], "grade": o["grade"], "score": o["score"]}})
        out["scopes"][sc] = {"n_scores": len(xs), "pct_agree": round(sum(i == j for i, j in zip(xs, ys)) / len(xs), 3),
                             "kappa": kappa(xs, ys), "disagreements": dis}
    arm0 = mine["baseline"]
    f = {r["id"]: r["need"] for r in first["arms"][arm0]["shown"]["rows"]}
    m2 = {r["id"]: r["need"] for r in mine["scopes"]["shown"]["rows"][arm0]}
    ids = sorted(m2)
    sil2 = ["n" if m2[i] == "n" else "y" for i in ids]
    sil1 = [f[i] for i in ids]
    out["silence_right"] = {"n": len(ids), "pct_agree": round(sum(i == j for i, j in zip(sil2, sil1)) / len(ids), 3),
                            "kappa": kappa(sil2, sil1),
                            "second_says_silence": sil2.count("n"), "first_says_silence": sil1.count("n"),
                            "disagree_ids": [i for i, x, y in zip(ids, sil2, sil1) if x != y]}
    (OUT / f"compare-{a.split}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for sc in ("heard", "shown"):
        s = out["scopes"][sc]
        print(f"{sc}: agree {s['pct_agree']:.1%} kappa {s['kappa']} ({len(s['disagreements'])} of {s['n_scores']} differ)")
    s = out["silence_right"]
    print(f"silence-was-right: agree {s['pct_agree']:.1%} kappa {s['kappa']} "
          f"(second {s['second_says_silence']}, first {s['first_says_silence']} of {s['n']})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("blind", "score", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--split", choices=["dev", "test"], default="test")
        if name == "blind":
            s.add_argument("--arms", required=True)
        if name == "score":
            s.add_argument("--grades", required=True)
            s.add_argument("--baseline", required=True)
    a = ap.parse_args()
    {"blind": cmd_blind, "score": cmd_score, "compare": cmd_compare}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
