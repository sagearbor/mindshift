"""scripts/recreplay/phone.py: MINDSHIFT_REPLAY_PHONE_CACHE reuses the phone
loop's output across replays of the same recording (off unless set)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from recreplay import phone  # noqa: E402


def _inputs(tmp_path):
    wav, meta = tmp_path / "a.wav", tmp_path / "meta.json"
    wav.write_bytes(b"RIFFfake-audio")
    meta.write_text(json.dumps({"turns": []}))
    return wav, meta


def test_cache_is_off_unless_the_variable_is_set(tmp_path, monkeypatch):
    monkeypatch.delenv("MINDSHIFT_REPLAY_PHONE_CACHE", raising=False)
    wav, meta = _inputs(tmp_path)
    assert phone._phone_cache_path(wav, meta, "earpiece", "same", None) is None


def test_cache_key_follows_audio_meta_mode_and_enrolment(tmp_path, monkeypatch):
    monkeypatch.setenv("MINDSHIFT_REPLAY_PHONE_CACHE", str(tmp_path / "cache"))
    wav, meta = _inputs(tmp_path)
    a = phone._phone_cache_path(wav, meta, "earpiece", "same", None)
    assert a == phone._phone_cache_path(wav, meta, "earpiece", "same", None)
    assert a != phone._phone_cache_path(wav, meta, "earpiece", "profile", None)
    meta.write_text(json.dumps({"turns": [1]}))
    assert a != phone._phone_cache_path(wav, meta, "earpiece", "same", None)


def test_a_cached_phone_loop_is_reused_without_running_tsx(tmp_path, monkeypatch):
    monkeypatch.setenv("MINDSHIFT_REPLAY_PHONE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(phone, "find_tsx", lambda: Path("/nonexistent/tsx"))
    wav, meta = _inputs(tmp_path)
    cached = phone._phone_cache_path(wav, meta, "earpiece", "same", None)
    cached.parent.mkdir(parents=True)
    cached.write_text(json.dumps({"sent": [{"text": "hello"}]}))

    def boom(*a, **k):
        raise AssertionError("the phone loop must not run on a cache hit")

    monkeypatch.setattr(phone.subprocess, "run", boom)
    out = phone.run_phone(wav, meta, tmp_path / "phone.json", mode="earpiece", enroll="same")
    assert out["sent"] == [{"text": "hello"}]
    assert (tmp_path / "phone.json").exists()
