import pytest

from rina.data.quality.checks import QualityConfig, ReviewDecision, ReviewQueue, assess

GOOD = "The study of the history of science is a field that shows how the ideas of one age are used by the next. " * 12


def test_good_text_passes():
    r = assess(GOOD, len(GOOD))
    assert r.passes_objective_checks and not r.flags


def test_objective_failures():
    assert "too_short" in assess("short", 5).failures[0]
    assert any("replacement" in f for f in assess(GOOD + "�", len(GOOD)).failures)
    assert "control_characters" in assess(GOOD + "\x01" * 50, len(GOOD)).failures


def test_flags_do_not_fail_but_route_to_human():
    r = assess(GOOD + " contact me at someone@example.org or 555-123-4567.", len(GOOD))
    assert r.passes_objective_checks
    assert "possible_email_address" in r.flags and "possible_phone_number" in r.flags


def test_non_english_flagged():
    text = "Der schnelle braune Fuchs springt über den faulen Hund und läuft weiter. " * 20
    assert any("stopword" in f for f in assess(text, len(text), QualityConfig()).flags)


def test_review_queue_rules(tmp_path):
    q = ReviewQueue(tmp_path)
    r = assess(GOOD, len(GOOD))
    q.enqueue("d1", r)
    q.enqueue("d2", r)
    assert q.pending() == ["d1", "d2"]
    with pytest.raises(ValueError):
        q.decide(
            ReviewDecision(document_id="d1", decision="approve", reviewer="x", reason="ok", evidence=[], decided_at="t")
        )
    with pytest.raises(ValueError):
        q.decide(
            ReviewDecision(document_id="d1", decision="reject", reviewer="x", reason=" ", evidence=[], decided_at="t")
        )
    q.decide(
        ReviewDecision(
            document_id="d1", decision="reject", reviewer="x", reason="license unclear", evidence=[], decided_at="t"
        )
    )
    assert q.pending() == ["d2"]
