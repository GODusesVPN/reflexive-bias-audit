"""Reflexive, baseline-relative bias auditing."""

from .bayes import (
    BayesianReport,
    BiasPosterior,
    baseline_posterior,
    bayesian_audit,
    dirichlet_posterior,
    log_likelihood,
    normalized_entropy,
    posterior_bias,
)
from .core import VALID_KINDS, AuditReport, Baseline, audit, correction_check, normalize, tvd
from .systemics import (
    LoopTrace,
    VarietyReport,
    critical_control,
    feedback_loop,
    mix,
    requisite_variety,
    sharpen,
    steer,
)

__version__ = "0.2.0"

__all__ = [
    "VALID_KINDS",
    "AuditReport",
    "BayesianReport",
    "Baseline",
    "BiasPosterior",
    "LoopTrace",
    "VarietyReport",
    "audit",
    "baseline_posterior",
    "bayesian_audit",
    "correction_check",
    "critical_control",
    "dirichlet_posterior",
    "feedback_loop",
    "log_likelihood",
    "mix",
    "normalize",
    "normalized_entropy",
    "posterior_bias",
    "requisite_variety",
    "sharpen",
    "steer",
    "tvd",
    "__version__",
]
