"""Second-grader tooling for the coach prompt comparison (scoring + agreement)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "recreplay"))
import coach_prompt_regrade as r  # noqa: E402


def test_moment_score_follows_the_written_rubric():
    assert r.moment_score("n", "", None) == 1.0          # silence where nothing was useful
    assert r.moment_score("o", "", None) == 0.5
    assert r.moment_score("y", "", None) == 0.0          # silence where a line was clearly wanted
    assert r.moment_score("n", "a line", "M") == 0.0     # a line where silence was right
    assert r.moment_score("n", "a line", "G") == 0.5
    assert [r.moment_score("y", "x", g) for g in "GMB"] == [1.0, 0.5, 0.0]
    assert [r.moment_score("o", "x", g) for g in "GMB"] == [1.0, 0.5, 0.0]


def test_kappa_matches_hand_computed_values():
    assert r.kappa(["y", "n", "y", "n"], ["y", "n", "y", "n"]) == 1.0
    assert r.kappa(["y", "y", "n", "n"], ["y", "n", "y", "n"]) == 0.0
    # po = 0.75, pe = 0.5*0.75 + 0.5*0.25 = 0.5
    assert r.kappa(["y", "y", "n", "n"], ["y", "y", "y", "n"]) == 0.5
    assert r.kappa(["y", "y"], ["y", "y"]) is None        # no variation: undefined, not a fake 1.0


def test_read_grades_parses_need_and_line_rows(tmp_path):
    p = tmp_path / "g.txt"
    p.write_text("# c\nN 3 y wearer heats up\nL 3 B M right idea, a bit off\nN 4 n\n")
    g = r.read_grades(p)
    assert g["need"] == {"3": "y", "4": "n"}
    assert g["line"] == {"3B": "M"}
    assert g["why_line"]["3B"] == "right idea, a bit off"
    assert g["why_need"]["3"] == "wearer heats up"


def test_paired_counts_wins_ties_losses():
    new = [{"id": "a", "item": "s1", "score": 1.0}, {"id": "b", "item": "s1", "score": 0.0}, {"id": "c", "item": "s2", "score": 0.5}]
    base = [{"id": "a", "item": "s1", "score": 0.5}, {"id": "b", "item": "s1", "score": 0.5}, {"id": "c", "item": "s2", "score": 0.5}]
    p = r.paired(new, base)
    assert (p["win"], p["tie"], p["loss"]) == (1, 1, 1)
    assert p["delta"] == 0.0
