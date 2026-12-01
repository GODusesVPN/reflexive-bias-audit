"""Bayesian epistemology layer.

The first-order audit treats the output distribution and baseline credibility as fixed numbers.
This layer treats both as beliefs:

- The output is a finite sample, so its bias is uncertain. A Dirichlet posterior over the
  output distribution yields a posterior over the bias distance itself, with a credible interval
  and the probability that the bias exceeds tolerance.
- Baseline credibility is a prior. Evidence (for example a held-out sample of the population
  actually served) updates it into a posterior over reference classes, so the choice of baseline
  becomes a revisable belief rather than a fixed stipulation.
- Normative baselines are not falsifiable by empirical evidence. They are kept out of the update
  and their prior weight is carried through unchanged, which keeps the is/ought line explicit.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from .core import Baseline, Dist, normalize, tvd

_EPS = 1e-9


@dataclass(frozen=True)
class BiasPosterior:
    """Posterior summary of the distance between a sampled distribution and one baseline."""

    baseline: str
    mean: float
    lower: float
    upper: float
    prob_biased: float

    def __str__(self) -> str:
        return (
            f"{self.baseline:<22} mean {self.mean:.3f}  "
            f"CI [{self.lower:.3f}, {self.upper:.3f}]  P(bias > tol) {self.prob_biased:.2f}"
        )


def dirichlet_posterior(counts: Mapping[str, float], prior: float = 1.0) -> dict[str, float]:
    """Dirichlet concentration parameters after observing ``counts`` with a symmetric prior."""
    if prior <= 0:
        raise ValueError("prior concentration must be positive")
    if any(v < 0 for v in counts.values()):
        raise ValueError("counts must be non-negative")
    if not counts:
        raise ValueError("counts must not be empty")
    return {k: v + prior for k, v in counts.items()}


def _sample_dirichlet(alpha: Mapping[str, float], rng: random.Random) -> dict[str, float]:
    draws = {k: rng.gammavariate(a, 1.0) for k, a in alpha.items()}
    total = sum(draws.values()) or 1.0
    return {k: v / total for k, v in draws.items()}


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    idx = q * (len(sorted_values) - 1)
    lo, hi = math.floor(idx), math.ceil(idx)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (idx - lo)


def posterior_bias(
    counts: Mapping[str, float],
    baseline: Baseline,
    tol: float = 0.05,
    prior: float = 1.0,
    draws: int = 2000,
    credible: float = 0.9,
    seed: int | None = 0,
) -> BiasPosterior:
    """Posterior over TVD(output, baseline) when the output is only known through ``counts``."""
    if draws < 2:
        raise ValueError("draws must be at least 2")
    if not 0 < credible < 1:
        raise ValueError("credible must be in (0, 1)")
    keys = set(counts) | set(baseline.distribution)
    alpha = dirichlet_posterior({k: counts.get(k, 0.0) for k in keys}, prior)
    rng = random.Random(seed)
    distances = sorted(tvd(_sample_dirichlet(alpha, rng), baseline.distribution) for _ in range(draws))
    tail = (1 - credible) / 2
    return BiasPosterior(
        baseline=baseline.name,
        mean=sum(distances) / draws,
        lower=_quantile(distances, tail),
        upper=_quantile(distances, 1 - tail),
        prob_biased=sum(d > tol for d in distances) / draws,
    )


def log_likelihood(evidence: Mapping[str, float], distribution: Dist) -> float:
    """Multinomial log-likelihood (up to a constant) of observed counts under a distribution."""
    p = normalize(distribution)
    return sum(n * math.log(max(p.get(k, 0.0), _EPS)) for k, n in evidence.items() if n > 0)


def baseline_posterior(evidence: Mapping[str, float], baselines: Sequence[Baseline]) -> dict[str, float]:
    """Update baseline credibility (prior) with evidence counts into a posterior over reference classes.

    Only empirical baselines are updated. Normative baselines keep their prior share of mass,
    because evidence about what *is* cannot confirm or refute a claim about what *ought* to be.
    """
    if not baselines:
        raise ValueError("at least one baseline is required")
    if any(v < 0 for v in evidence.values()):
        raise ValueError("evidence counts must be non-negative")
    total_prior = sum(b.credibility for b in baselines)
    if total_prior <= 0:
        raise ValueError("total baseline credibility must be positive")

    empirical = [b for b in baselines if b.kind != "normative"]
    normative = [b for b in baselines if b.kind == "normative"]
    posterior = {b.name: b.credibility / total_prior for b in normative}

    empirical_mass = sum(b.credibility for b in empirical) / total_prior
    if empirical and empirical_mass > 0:
        logs = {
            b.name: math.log(b.credibility) + log_likelihood(evidence, b.distribution)
            for b in empirical
            if b.credibility > 0
        }
        top = max(logs.values())
        weights = {k: math.exp(v - top) for k, v in logs.items()}
        z = sum(weights.values())
        for b in empirical:
            posterior[b.name] = empirical_mass * weights.get(b.name, 0.0) / z
    else:
        for b in empirical:
            posterior[b.name] = 0.0
    return {b.name: posterior[b.name] for b in baselines}


def normalized_entropy(weights: Mapping[str, float]) -> float:
    """Shannon entropy scaled to [0, 1]; 1 means maximal indecision between options."""
    p = normalize(weights)
    if len(p) <= 1:
        return 0.0
    h = -sum(v * math.log(v) for v in p.values() if v > 0)
    return h / math.log(len(p))


@dataclass
class BayesianReport:
    posteriors: dict[str, BiasPosterior]
    baseline_weights: dict[str, float]
    expected_bias: float
    prob_biased: float
    reference_uncertainty: float
    verdict: str
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = ["Posterior bias per baseline:"]
        lines += [f"  {p}" for p in self.posteriors.values()]
        lines.append("Posterior baseline weights:")
        lines += [f"  {k:<22} {v:.3f}" for k, v in self.baseline_weights.items()]
        lines.append(f"Model-averaged expected bias: {self.expected_bias:.3f}")
        lines.append(f"Model-averaged P(biased): {self.prob_biased:.2f}")
        lines.append(f"Reference-class uncertainty (entropy): {self.reference_uncertainty:.2f}")
        lines.append(f"Verdict: {self.verdict}")
        lines += [f"  - {n}" for n in self.notes]
        return "\n".join(lines)


def bayesian_audit(
    output_counts: Mapping[str, float],
    baselines: Sequence[Baseline],
    evidence: Mapping[str, float] | None = None,
    tol: float = 0.05,
    confidence: float = 0.9,
    prior: float = 1.0,
    draws: int = 2000,
    seed: int | None = 0,
) -> BayesianReport:
    """Bias audit under uncertainty about both the output and the right reference class.

    Verdicts:
    - ``credibly-biased``: model-averaged P(biased) >= confidence.
    - ``credibly-unbiased``: model-averaged P(biased) <= 1 - confidence.
    - ``undetermined``: the evidence does not settle the question; collect more data or justify a baseline.
    """
    if not 0.5 < confidence < 1:
        raise ValueError("confidence must be in (0.5, 1)")
    if not baselines:
        raise ValueError("at least one baseline is required")
    posteriors = {
        b.name: posterior_bias(output_counts, b, tol=tol, prior=prior, draws=draws, seed=seed) for b in baselines
    }
    if evidence is None:
        total = sum(b.credibility for b in baselines)
        if total <= 0:
            raise ValueError("total baseline credibility must be positive")
        weights = {b.name: b.credibility / total for b in baselines}
    else:
        weights = baseline_posterior(evidence, baselines)

    expected = sum(weights[k] * p.mean for k, p in posteriors.items())
    prob = sum(weights[k] * p.prob_biased for k, p in posteriors.items())
    uncertainty = normalized_entropy(weights) if sum(weights.values()) > 0 else 0.0

    if prob >= confidence:
        verdict = "credibly-biased"
    elif prob <= 1 - confidence:
        verdict = "credibly-unbiased"
    else:
        verdict = "undetermined"

    notes: list[str] = []
    n = sum(output_counts.values())
    wide = [p.baseline for p in posteriors.values() if p.lower <= tol < p.upper]
    if wide:
        notes.append(
            f"Credible interval straddles tolerance for: {', '.join(wide)} (n={n:g}); more samples would sharpen it."
        )
    if uncertainty > 0.8:
        notes.append("Reference class is nearly undecided: the verdict rests on which baseline you justify.")
    normative_mass = sum(weights[b.name] for b in baselines if b.kind == "normative")
    if evidence is not None and normative_mass > 0:
        notes.append(
            f"Normative baselines hold {normative_mass:.0%} of weight untouched by evidence: an explicit value choice."
        )
    return BayesianReport(posteriors, weights, expected, prob, uncertainty, verdict, notes)
