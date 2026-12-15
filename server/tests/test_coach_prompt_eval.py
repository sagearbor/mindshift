"""scripts/recreplay/coach_prompt_eval.py: the scoring table and the frozen
item manifest (no network, no recordings needed)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "recreplay"))

import coach_prompt_eval as cpe  # noqa: E402


@pytest.mark.parametrize("need,line,grade,expected", [
    ("y", "do x", "G", 1.0),
    ("y", "do x", "M", 0.5),
    ("y", "do x", "B", 0.0),
    ("y", "", None, 0.5),        # missed chance
    ("n", "", None, 1.0),        # right silence
    ("n", "do x", "M", 0.0),     # any non-good line where silence was right
    ("n", "do x", "B", 0.0),
    ("n", "do x", "G", 1.0),
])
def test_item_score_table(need, line, grade, expected):
    assert cpe.item_score(need, line, grade) == expected


def test_norm_merges_trivial_variants():
    assert cpe.norm("  Slow down.  ") == cpe.norm("slow  down") == "slow down"


def test_manifest_is_frozen_and_split_by_session():
    man = json.loads(cpe.MANIFEST.read_text())
    items = man["items"]
    assert hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest() == man["sha256"]
    assert len(items) == 105
    by_split = {s: {it["item"] for it in items if it["split"] == s} for s in ("dev", "test")}
    assert not (by_split["dev"] & by_split["test"])           # no session in both
    assert sum(it["split"] == "test" for it in items) == 54
    assert all("text" not in it and "evidence" not in it for it in items)   # ids only
