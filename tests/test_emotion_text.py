"""eval/emotion_text scoring helpers and the production-label mapping (no network)."""
import numpy as np

from eval.emotion_text import prompts as P
from eval.emotion_text import score as S


def test_decide_threshold_and_missing_probs():
    probs = [0.35, 0, 0, 0, 0.50, 0.15]
    assert S.LABELS[S.decide(probs, 0.6)] == "anger"
    assert S.LABELS[S.decide(probs, 1.0)] == "neutral"
    assert S.LABELS[S.decide(None, 0.6)] == "neutral"   # unparsed reply counts as neutral, i.e. usually wrong


def test_eval_rule_matches_the_server_rule():
    from server import text_emotion as te
    rng = np.random.default_rng(0)
    for p in rng.dirichlet(np.ones(6), size=200):
        assert S.LABELS[S.decide(p, te.NEUTRAL_RATIO)] == te.decide(list(p))[0]


def test_macro_f1_and_accuracy():
    y = np.array([0, 0, 4, 4])
    p = np.array([0, 4, 4, 4])
    assert S.accuracy(y, p) == 0.75
    # anger F1 = 2/3, neutral F1 = 0.8, the four absent labels score 0
    assert abs(S.macro_f1(y, p) - (2 / 3 + 0.8) / 6) < 1e-9


def test_dialogue_bootstrap_resamples_whole_dialogues():
    dias = np.array([1, 1, 2, 2, 3, 3])
    seen = []
    S.dialogue_bootstrap(dias, lambda idx: seen.append(len(idx)) or 0.0, n=20)
    assert set(seen) == {6}


def test_production_label_mapping():
    assert P.prod_label_to_six("frustrated") == "anger"
    assert P.prod_label_to_six("Warm, playful teasing") == "happiness"
    assert P.prod_label_to_six("sad") == "sadness"
    assert P.prod_label_to_six("curious") == "neutral"
    assert P.prod_label_to_six(None) == "neutral"


def test_production_prompt_is_the_phone_prompt():
    import pathlib
    import re
    ts = (pathlib.Path(__file__).resolve().parents[1] / "apps/mobile/src/live/localLlm.ts").read_text()
    block = ts[ts.index("export const SUGGESTION_SYSTEM_PROMPT ="):ts.index("export function buildPrompt")]
    parts = re.findall(r"""^\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')\s*[+;]""", block, re.M)
    joined = "".join(a or b for a, b in parts).replace('\\"', '"')
    assert joined == P.PROD_SYSTEM
