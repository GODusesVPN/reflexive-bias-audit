import pytest

from rba import AuditReport, Baseline, audit


def test_faithful_to_skewed_data_is_contested(training, world, parity):
    output = {"white": 0.82, "black": 0.06, "asian": 0.07, "other": 0.05}
    r = audit(output, training, [world, parity])

    assert isinstance(r, AuditReport)
    assert r.verdict == "baseline-contested"
    assert r.amplification == pytest.approx(0.02)
    assert r.first_order["training_data"] <= 0.05
    assert r.first_order["world_population"] > 0.05
    assert any("Faithful only to: training_data" in n for n in r.notes)
    assert any("inherits sampling bias" in n for n in r.notes)
    assert any("second-order sensitivity" in n for n in r.notes)


def test_training_data_not_in_skew(training, world):
    r = audit(training, training, [world])
    assert set(r.data_skew) == {"world_population"}
    assert set(r.first_order) == {"training_data", "world_population"}


def test_unbiased_under_all_baselines():
    d = {"a": 0.5, "b": 0.5}
    r = audit(d, d, [Baseline("pop", d, "empirical-population")])
    assert r.verdict == "unbiased-under-all-baselines"
    assert r.baseline_sensitivity == 0.0
    assert r.weighted_bias == 0.0
    assert r.notes == []


def test_biased_under_all_baselines_flags_amplification(training, world):
    output = {"white": 0.0, "black": 0.0, "asian": 0.0, "other": 1.0}
    r = audit(output, training, [world])
    assert r.verdict == "biased-under-all-baselines"
    assert any("diverges from its own data" in n for n in r.notes)


def test_sensitivity_is_range_of_first_order(training, world, parity):
    r = audit(training, training, [world, parity])
    vals = r.first_order.values()
    assert r.baseline_sensitivity == pytest.approx(max(vals) - min(vals))


def test_weighted_bias_uses_credibility():
    d = {"a": 1.0, "b": 0.0}
    far = {"a": 0.0, "b": 1.0}
    low = audit(d, d, [Baseline("far", far, "normative", credibility=0.0)])
    high = audit(d, d, [Baseline("far", far, "normative", credibility=3.0)])
    assert low.weighted_bias == pytest.approx(0.0)
    assert high.weighted_bias == pytest.approx(0.75)  # (1*0 + 3*1) / 4


def test_tolerance_changes_verdict(training, world):
    output = {"white": 0.82, "black": 0.06, "asian": 0.07, "other": 0.05}
    assert audit(output, training, [world], tol=0.01).verdict == "biased-under-all-baselines"
    assert audit(output, training, [world], tol=0.99).verdict == "unbiased-under-all-baselines"


def test_reserved_name_rejected(training):
    with pytest.raises(ValueError, match="reserved"):
        audit(training, training, [Baseline("training_data", training, "empirical-sample")])


def test_no_extra_baselines(training):
    r = audit(training, training, [])
    assert r.verdict == "unbiased-under-all-baselines"
    assert r.data_skew == {}


def test_str_report(training, world):
    text = str(audit(training, training, [world]))
    assert "First-order distance" in text
    assert "Second-order baseline sensitivity" in text
    assert "Verdict: baseline-contested" in text
