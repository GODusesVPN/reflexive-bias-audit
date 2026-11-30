import pytest

from rba import VALID_KINDS, Baseline


@pytest.mark.parametrize("kind", sorted(VALID_KINDS))
def test_valid_kinds(kind):
    assert Baseline("b", {"a": 1.0}, kind).kind == kind


def test_defaults():
    b = Baseline("b", {"a": 1.0}, "normative")
    assert b.credibility == 1.0
    assert b.rationale == ""


def test_rejects_unknown_kind():
    with pytest.raises(ValueError, match="kind must be one of"):
        Baseline("b", {"a": 1.0}, "vibes")


def test_rejects_negative_credibility():
    with pytest.raises(ValueError, match="credibility"):
        Baseline("b", {"a": 1.0}, "normative", credibility=-0.1)


def test_rejects_empty_distribution():
    with pytest.raises(ValueError):
        Baseline("b", {}, "normative")
