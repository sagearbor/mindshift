#!/usr/bin/env python3
"""coach_scorecard.py - one command, one page: what does the live coach do
TODAY on every recorded conversation we have?

    tmp/venv/bin/python scripts/coach_scorecard.py                 # everything, offline, no network
    tmp/venv/bin/python scripts/coach_scorecard.py --committed-only  # just the fixtures in git (what pytest gates)
    tmp/venv/bin/python scripts/coach_scorecard.py --only maggiano3  # one fixture
    tmp/venv/bin/python scripts/coach_scorecard.py --record --budget-usd 0.50   # fill LLM cache misses (paid, capped)

Every fixture is replayed through the real code: the phone's on-device loop
(tsx) for frozen recordings, then the real server on a local uvicorn, with
the coach LLM answered from a cache. Out come ``scorecard.json`` and
``scorecard.html``: per recording and pooled - nudges, nudges per 10 minutes,
whose turn they answered, who was talking when they landed, latency, label
leaks, empty / repeated lines, speaker-count sanity, tone summary, a timeline
per recording and a pooled bar chart.

OFFLINE IS THE DEFAULT and it means it: API keys are removed from the
process, transcripts come from the fixture, and a coach prompt without a
cached reply is a counted miss - that fixture is listed as INCOMPLETE and
left out of the pooled numbers. Nothing is ever invented. ``--record`` is the
only way a real model is called (on misses only, replies are stored, spend
is capped by server/spend_ledger.py).

Fixtures:
  server/tests/fixtures/scorecard/manifest.json   committed (scenes + two short real clips; no tsx needed)
  tmp/recordings/fixtures/<name>/                 private frozen recordings (scripts/recording_replay.py)

Recordings stream in REAL TIME (speed 1) so latency means something: a full
run takes about (total audio minutes / --jobs). Exit status: 0 = the card
was written; 1 = no fixture could be replayed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT / "server", REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_KEYS = ("ANTHROPIC_API_KEY", "DEEPGRAM_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", type=Path, help="recordings root (default: tmp/recordings of this or the main checkout)")
    ap.add_argument("--committed-only", action="store_true", help="only the fixtures committed in git")
    ap.add_argument("--only", action="append", default=[], metavar="NAME", help="only this fixture (repeatable)")
    ap.add_argument("--out", type=Path, help="output directory (default: <recordings>/scorecard, else ./tmp/scorecard)")
    ap.add_argument("--cache", type=Path, help="LLM cache root for recordings (default: <recordings>/scorecard_llm_cache)")
    ap.add_argument("--model", default=None, help="coach model whose cached replies to use (default: claude-haiku-5-5)")
    ap.add_argument("--record", action="store_true", help="call the real model on a cache miss and store the reply (paid)")
    ap.add_argument("--budget-usd", type=float, default=0.50, help="with --record: hard spend cap for this run")
    ap.add_argument("--jobs", type=int, default=4, help="recordings replayed at once (each its own local server)")
    ap.add_argument("--speed", type=float, default=None,
                    help="stream N x real time (default 1 for recordings, 8 for committed dumps; >1 makes latency meaningless)")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="set a coach flag for this run (repeatable), e.g. --env MINDSHIFT_SPEAK_MIN_GAP_S=45. Every other "
                         "coach flag is forced to its production default; the overrides are printed on the card")
    ap.add_argument("--findings", type=Path, help="an HTML snippet to put at the top of the page (hand-written notes)")
    ap.add_argument("--title", default="Coach scorecard")
    ap.add_argument("--keep-bundles", action="store_true", help="also write each replay's full bundle to <out>/bundles/")
    ap.add_argument("--write-expected", action="store_true",
                    help="with --committed-only: pin this run's lines as server/tests/fixtures/scorecard/expected.json "
                         "(the snapshot server/tests/test_coach_scorecard_gate.py compares against)")
    ap.add_argument("--remeasure", action="store_true",
                    help="no replay: rebuild the card from the bundles a previous --keep-bundles run left in <out>/bundles/")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--row-out", type=Path, help=argparse.SUPPRESS)
    return ap


def _prepare_env(args, out: Path, recordings: Path | None) -> None:
    """Before anything imports the server: offline = no keys at all."""
    os.environ.pop("MINDSHIFT_REPLAY_LLM_CACHE", None)
    if recordings is not None:
        os.environ.setdefault("MINDSHIFT_RECORDINGS_DIR", str(recordings))
        private = recordings.parent / "private_fixtures"
        if private.is_dir():
            os.environ.setdefault("MINDSHIFT_PRIVATE_FIXTURES", str(private))
    if args.record:
        from recreplay import stt

        stt.load_dotenv_into_environ()
        os.environ["MINDSHIFT_SPEND_LEDGER_ON"] = "1"
        os.environ["MINDSHIFT_SPEND_LEDGER"] = str(out / "api-spend.json")
        os.environ["MINDSHIFT_SPEND_CAP_USD"] = str(args.budget_usd)
    else:
        for k in _KEYS:
            os.environ.pop(k, None)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _resolve(args):
    from recreplay import scorecard as sc

    recordings = None if args.committed_only else (args.recordings or sc.main_tmp_recordings())
    out = args.out or ((recordings / "scorecard") if recordings else REPO_ROOT / "tmp" / "scorecard")
    cache = args.cache or ((recordings / "scorecard_llm_cache") if recordings else None)
    return recordings, out, cache


def _env(args) -> dict[str, str]:
    out = {}
    for item in args.env:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--env wants KEY=VALUE, got {item!r}")
        out[key.strip()] = value
    return out


def _speed(args, fx) -> float:
    return args.speed if args.speed is not None else (8.0 if fx.kind == "dump" else 1.0)


def run_one(args) -> int:
    from recreplay import scorecard as sc

    recordings, out, cache = _resolve(args)
    _prepare_env(args, out, recordings)
    fx = next((f for f in sc.discover(recordings) if f.name == args.one), None)
    if fx is None:
        print(f"[scorecard] no fixture named {args.one!r}")
        return 1
    row = sc.run_fixture(
        fx, cache_root=cache if fx.kind == "recording" else None, model=args.model or sc.DEFAULT_MODEL,
        record=args.record, speed=_speed(args, fx), env=_env(args),
        keep_bundle=(out / "bundles" / f"{fx.name}.json") if args.keep_bundles else None)
    args.row_out.parent.mkdir(parents=True, exist_ok=True)
    args.row_out.write_text(json.dumps(row))
    return 0


def _spawn(fixtures, args, out: Path, argv: list[str]) -> list[dict]:
    """Each fixture in its own process (own local server on a free port)."""
    rows_dir, logs = out / "rows", out / "logs"
    rows_dir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, str(Path(__file__).resolve())] + argv
    pending, running, rows = list(fixtures), [], []
    from recreplay import scorecard as sc

    while pending or running:
        while pending and len(running) < max(1, args.jobs):
            fx = pending.pop(0)
            row_path = rows_dir / f"{fx.name}.json"
            row_path.unlink(missing_ok=True)
            log = open(logs / f"{fx.name}.log", "w")
            proc = subprocess.Popen(base + ["--one", fx.name, "--row-out", str(row_path)], stdout=log,
                                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=os.environ.copy())
            running.append((fx, proc, log, row_path, time.monotonic()))
        for item in list(running):
            fx, proc, log, row_path, t0 = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            if row_path.exists():
                row = json.loads(row_path.read_text())
            else:
                row = sc.skipped_row(fx, f"replay process exited {proc.returncode} without a result "
                                         f"(log: {logs / (fx.name + '.log')})", status="failed")
            rows.append(row)
            extra = f" - {row.get('status_reason')}" if row.get("status") != "ok" else \
                f" - {row['counts']['voiced']} voiced, {row['counts']['buzz']} buzz"
            print(f"[scorecard] {fx.name}: {row['status']}{extra} ({time.monotonic() - t0:.0f} s)", flush=True)
        if running:
            time.sleep(0.5)
    return rows


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.one:
        return run_one(args)
    from recreplay import scorecard as sc

    recordings, out, cache = _resolve(args)
    out.mkdir(parents=True, exist_ok=True)
    _prepare_env(args, out, recordings)
    fixtures = sc.discover(recordings)
    if args.only:
        fixtures = [f for f in fixtures if f.name in set(args.only)]
    if not fixtures:
        print("[scorecard] no fixtures found")
        return 1
    model = args.model or sc.DEFAULT_MODEL
    print(f"[scorecard] {len(fixtures)} fixture(s); model {model}; "
          f"{'RECORD (paid, cap $%.2f)' % args.budget_usd if args.record else 'offline, no network'}; out {out}", flush=True)
    child_argv = []
    skip = False
    for a in argv:  # children get everything except the selection of fixtures
        if skip:
            skip = False
            continue
        if a == "--only":
            skip = True
            continue
        if a.startswith("--only="):
            continue
        child_argv.append(a)
    for flag, value in (("--out", out), ("--cache", cache)):
        if value is not None and flag not in child_argv:
            child_argv += [flag, str(value)]
    if args.remeasure:
        rows = []
        for fx in fixtures:
            path = out / "bundles" / f"{fx.name}.json"
            if not path.exists():
                rows.append(sc.skipped_row(fx, f"no kept bundle at {path} (run once with --keep-bundles)"))
                continue
            with sc.production_env(_env(args)):
                rows.append(sc.measure(json.loads(path.read_text()), group=fx.group, kind=fx.kind))
    else:
        rows = _spawn(fixtures, args, out, child_argv)
    spend = None
    ledger = out / "api-spend.json"
    if ledger.exists():
        spend = round(float(json.loads(ledger.read_text()).get("total_usd") or 0.0), 4)
    command = "python scripts/coach_scorecard.py" + ("" if not argv else " " + " ".join(
        a for a in argv if a not in ("--record", "--write-expected", "--remeasure")))
    card = sc.assemble(rows, model=model, record=args.record, command=command, spend_usd=spend, env=_env(args),
                       unfrozen=sc.unfrozen_inbox(recordings) if not args.only else None)
    (out / "scorecard.json").write_text(json.dumps(card, indent=1))
    findings = args.findings.read_text() if args.findings and args.findings.exists() else ""
    (out / "scorecard.html").write_text(sc.render_html(card, findings_html=findings, title=args.title))
    if args.write_expected:
        if not args.committed_only or args.only:
            print("[scorecard] --write-expected needs --committed-only and no --only: nothing pinned")
        else:
            (sc.COMMITTED / "expected.json").write_text(json.dumps(sc.stable(card), indent=1, ensure_ascii=False) + "\n")
            print(f"[scorecard] pinned {sc.COMMITTED / 'expected.json'}")
    p = card["pooled"]
    print(f"[scorecard] pooled over {p['fixtures']} complete fixture(s), {p['minutes']} min: "
          f"{p['counts']['voiced']} voiced + {p['counts']['buzz']} buzz = {p['nudges_per_10min']} nudges / 10 min; "
          f"label leaks {p['label_leaks']}, empty {p['empty_nudges']}, repeats {p['duplicate_nudges']}, "
          f"cap breaks {p['quiet_cap_violations']}")
    for s in card["not_in_pooled"]:
        print(f"[scorecard]   NOT POOLED {s['name']} ({s['status']}): {s['reason']}")
    if card["unfrozen_inbox"]["count"]:
        print(f"[scorecard]   NOT REPLAYED: {card['unfrozen_inbox']['count']} inbox recording(s) never frozen as a fixture "
              f"({card['unfrozen_inbox']['by_prefix']})")
    if spend is not None:
        print(f"[scorecard] ledger spend so far in {ledger}: ${spend:.4f} (estimated at the ledger's Haiku prices)")
    print(f"[scorecard] {out / 'scorecard.html'}\n[scorecard] {out / 'scorecard.json'}")
    return 0 if any(r.get("status") in ("ok", "incomplete") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
