"""The shared paid-call ledger refuses calls past its cap and records spend."""
import json

import pytest

import spend_ledger
from llm_cache import LLMResponseCache


class _FakeClient:
    model = "claude-haiku-4-5"

    def __init__(self):
        self.calls = 0

    def complete(self, **kw):
        self.calls += 1
        return "ok" * 50


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    p = tmp_path / "spend.json"
    monkeypatch.setenv("MINDSHIFT_SPEND_LEDGER", str(p))
    monkeypatch.setenv("MINDSHIFT_SPEND_LEDGER_ON", "1")
    return p


def test_miss_is_recorded_and_hit_is_free(ledger, tmp_path):
    client = _FakeClient()
    cache = LLMResponseCache(client, cache_dir=tmp_path / "c")
    cache.complete(system="s" * 400, user="u" * 400)
    cache.complete(system="s" * 400, user="u" * 400)
    data = json.loads(ledger.read_text())
    assert client.calls == 1
    assert len(data["calls"]) == 1 and data["total_usd"] > 0


def test_cap_refuses_before_calling(ledger, tmp_path, monkeypatch):
    ledger.write_text(json.dumps({"cap_usd": 0.0001, "total_usd": 0.0, "calls": []}))
    client = _FakeClient()
    cache = LLMResponseCache(client, cache_dir=tmp_path / "c")
    with pytest.raises(spend_ledger.SpendCapExceeded):
        cache.complete(system="s" * 4000, user="u" * 4000, max_tokens=512)
    assert client.calls == 0


def test_env_cannot_raise_the_file_cap(ledger, monkeypatch):
    ledger.write_text(json.dumps({"cap_usd": 1.0, "total_usd": 0.99, "calls": []}))
    monkeypatch.setenv("MINDSHIFT_SPEND_CAP_USD", "100")
    with pytest.raises(spend_ledger.SpendCapExceeded):
        spend_ledger.reserve("anthropic", 0.05)


def test_disabled_is_a_noop(tmp_path, monkeypatch):
    monkeypatch.setenv("MINDSHIFT_SPEND_LEDGER", str(tmp_path / "x.json"))
    monkeypatch.delenv("MINDSHIFT_SPEND_LEDGER_ON", raising=False)
    spend_ledger.reserve("anthropic", 999)
    spend_ledger.record("anthropic", 1.0)
    assert not (tmp_path / "x.json").exists()


def test_llm_cost_uses_the_models_own_price():
    args = dict(system="s" * 4000, user="u" * 4000, max_tokens=1000)
    haiku45 = spend_ledger.llm_cost(model="claude-haiku-4-5-20251001", **args)
    haiku55 = spend_ledger.llm_cost(model="claude-haiku-5-5", **args)
    sonnet = spend_ledger.llm_cost(model="claude-sonnet-5", **args)
    # Haiku 4.5: 2000 input tokens at $1/M + 1000 output at $5/M.
    assert haiku45 == pytest.approx(2000 * 1e-6 + 1000 * 5e-6)
    # Haiku 5.5: $0.10 / $0.50 per M, and ~1.3x the tokens for the same text
    # (max_tokens is already a token count, so it is not scaled).
    assert haiku55 == pytest.approx(2000 * 1.3 * 0.1e-6 + 1000 * 0.5e-6)
    assert sonnet > haiku45 > haiku55


def test_llm_cost_defaults_to_the_configured_model(monkeypatch):
    args = dict(system="s" * 4000, user="u" * 4000, out_text="o" * 400)
    monkeypatch.setenv("MINDSHIFT_MODEL", "claude-haiku-5-5")
    assert spend_ledger.llm_cost(**args) == spend_ledger.llm_cost(model="claude-haiku-5-5", **args)
    monkeypatch.delenv("MINDSHIFT_MODEL")
    assert spend_ledger.llm_cost(**args) == spend_ledger.llm_cost(
        model="claude-haiku-4-5-20251001", **args)


def test_unknown_model_is_priced_at_the_highest_known_rate():
    # A cap that under-counts is worse than one that over-counts.
    args = dict(system="s" * 4000, user="u" * 4000, max_tokens=1000)
    assert spend_ledger.llm_cost(model="some-new-model", **args) >= spend_ledger.llm_cost(
        model="claude-opus-5", **args)


def test_cache_records_spend_at_the_clients_model_price(ledger, tmp_path):
    class _Haiku55(_FakeClient):
        model = "claude-haiku-5-5"

    a, b = _FakeClient(), _Haiku55()
    LLMResponseCache(a, cache_dir=tmp_path / "a").complete(system="s" * 4000, user="u" * 4000)
    first = json.loads(ledger.read_text())["total_usd"]
    LLMResponseCache(b, cache_dir=tmp_path / "b").complete(system="s" * 4000, user="u" * 4000)
    second = json.loads(ledger.read_text())["total_usd"] - first
    assert 0 < second < first / 5
