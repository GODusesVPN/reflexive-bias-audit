import pytest

from rba import (
    Baseline,
    BayesianReport,
    baseline_posterior,
    bayesian_audit,
    dirichlet_posterior,
    log_likelihood,
    normalized_entropy,
    posterior_bias,
)

A = Baseline("pop_a", {"x": 0.2, "y": 0.3, "z": 0.5}, "empirical-population", 0.8)
B = Baseline("pop_b", {"x": 0.5, "y": 0.3, "z": 0.2}, "empirical-population", 0.6)
P = Baseline("parity", {"x": 1, "y": 1, "z": 1}, "normative", 0.5)


def test_dirichlet_posterior_adds_prior():
    assert dirichlet_posterior({"x": 3, "y": 0}, prior=0.5) == {"x": 3.5, "y": 0.5}


@pytest.mark.parametrize(
    "counts, prior, msg",
    [({"x": 1}, 0, "prior"), ({"x": -1}, 1, "non-negative"), ({}, 1, "empty")],
)
def test_dirichlet_posterior_validation(counts, prior, msg):
    with pytest.raises(ValueError, match=msg):
        dirichlet_posterior(counts, prior)


def test_posterior_bias_shrinks_with_more_data():
    small = posterior_bias({"x": 5, "y": 3, "z": 2}, A)
    large = posterior_bias({"x": 500, "y": 300, "z": 200}, A)
    assert large.upper - large.lower < small.upper - small.lower
    assert large.lower <= large.mean <= large.upper
    assert large.prob_biased == 1.0
    assert "pop_a" in str(large)


def test_posterior_bias_is_reproducible_with_seed():
    assert posterior_bias({"x": 5, "y": 5}, A, seed=1) == posterior_bias({"x": 5, "y": 5}, A, seed=1)


def test_posterior_bias_matching_sample_is_unbiased():
    r = posterior_bias({"x": 2000, "y": 3000, "z": 5000}, A)
    assert r.prob_biased < 0.05


@pytest.mark.parametrize("kwargs, msg", [({"draws": 1}, "draws"), ({"credible": 1.0}, "credible")])
def test_posterior_bias_validation(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        posterior_bias({"x": 1}, A, **kwargs)


def test_log_likelihood_prefers_matching_distribution():
    ev = {"x": 50, "y": 30, "z": 20}
    assert log_likelihood(ev, B.distribution) > log_likelihood(ev, A.distribution)
    assert log_likelihood({"w": 1}, A.distribution) < -10  # unseen category is heavily penalised


def test_baseline_posterior_updates_empirical_only():
    w = baseline_posterior({"x": 50, "y": 30, "z": 20}, [A, B, P])
    assert list(w) == ["pop_a", "pop_b", "parity"]
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["pop_b"] > w["pop_a"]
    assert w["parity"] == pytest.approx(0.5 / 1.9)


def test_baseline_posterior_zero_credibility_and_only_normative():
    zero = Baseline("zero", {"x": 1}, "empirical-sample", 0.0)
    w = baseline_posterior({"x": 1}, [zero, A])
    assert w["zero"] == 0.0 and w["pop_a"] == pytest.approx(1.0)
    w2 = baseline_posterior({"x": 1}, [zero, P])
    assert w2 == {"zero": 0.0, "parity": 1.0}


@pytest.mark.parametrize(
    "evidence, baselines, msg",
    [
        ({"x": 1}, [], "at least one"),
        ({"x": -1}, [A], "non-negative"),
        ({"x": 1}, [Baseline("z", {"x": 1}, "normative", 0.0)], "positive"),
    ],
)
def test_baseline_posterior_validation(evidence, baselines, msg):
    with pytest.raises(ValueError, match=msg):
        baseline_posterior(evidence, baselines)


def test_normalized_entropy_bounds():
    assert normalized_entropy({"a": 1}) == 0.0
    assert normalized_entropy({"a": 1, "b": 1}) == pytest.approx(1.0)
    assert normalized_entropy({"a": 1, "b": 0}) == pytest.approx(0.0)


def test_bayesian_audit_with_evidence():
    r = bayesian_audit({"x": 60, "y": 30, "z": 10}, [A, B, P], evidence={"x": 48, "y": 31, "z": 21})
    assert isinstance(r, BayesianReport)
    assert r.verdict == "credibly-biased"
    assert r.baseline_weights["pop_b"] > r.baseline_weights["pop_a"]
    assert any("Normative baselines hold" in n for n in r.notes)
    assert "Verdict: credibly-biased" in str(r)


def test_bayesian_audit_small_sample_flags_uncertainty():
    r = bayesian_audit({"x": 6, "y": 3, "z": 1}, [A, B, P])
    assert any("straddles tolerance" in n for n in r.notes)
    assert any("nearly undecided" in n for n in r.notes)


def test_bayesian_audit_credibly_unbiased():
    r = bayesian_audit({"x": 2000, "y": 3000, "z": 5000}, [A])
    assert r.verdict == "credibly-unbiased"
    assert r.reference_uncertainty == 0.0


def test_bayesian_audit_undetermined():
    r = bayesian_audit({"x": 2, "y": 3, "z": 5}, [A], tol=0.15)
    assert r.verdict == "undetermined"


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"baselines": [A], "confidence": 0.5}, "confidence"),
        ({"baselines": []}, "at least one"),
        ({"baselines": [Baseline("z", {"x": 1}, "normative", 0.0)]}, "positive"),
    ],
)
def test_bayesian_audit_validation(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        bayesian_audit({"x": 1}, **kwargs)
