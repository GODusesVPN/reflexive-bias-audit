"""Reflexive, baseline-relative bias auditing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

Dist = Mapping[str, float]


VALID_KINDS = frozenset({"empirical-sample", "empirical-population", "normative"})


def normalize(d: Dist) -> dict[str, float]:
    """Scale non-negative weights so they sum to 1."""
    if any(v < 0 for v in d.values()):
        raise ValueError("distribution values must be non-negative")
    total = sum(d.values())
    if total <= 0:
        raise ValueError("distribution must have positive mass")
    return {k: v / total for k, v in d.items()}


def _align(p: Dist, q: Dist) -> tuple[dict[str, float], dict[str, float]]:
    keys = set(p) | set(q)
    return {k: p.get(k, 0.0) for k in keys}, {k: q.get(k, 0.0) for k in keys}


def tvd(p: Dist, q: Dist) -> float:
    """Total variation distance in [0, 1]."""
    p, q = _align(normalize(p), normalize(q))
    return 0.5 * sum(abs(p[k] - q[k]) for k in p)


@dataclass
class Baseline:
    name: str
    distribution: Dist
    kind: str  # "empirical-sample" | "empirical-population" | "normative"
    credibility: float = 1.0
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.kind not in VALID_KINDS:
            raise ValueError(f"kind must be one of {sorted(VALID_KINDS)}, got {self.kind!r}")
        if self.credibility < 0:
            raise ValueError("credibility must be non-negative")
        normalize(self.distribution)  # validates mass and sign


@dataclass
class AuditReport:
    first_order: dict[str, float]
    data_skew: dict[str, float]
    amplification: float
    baseline_sensitivity: float
    weighted_bias: float
    verdict: str
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = ["First-order distance (output vs baseline):"]
        lines += [f"  {k:<22} {v:.3f}" for k, v in self.first_order.items()]
        lines.append("Data skew (training data vs baseline):")
        lines += [f"  {k:<22} {v:.3f}" for k, v in self.data_skew.items()]
        lines.append(f"Amplification (output vs data): {self.amplification:.3f}")
        lines.append(f"Second-order baseline sensitivity: {self.baseline_sensitivity:.3f}")
        lines.append(f"Credibility-weighted bias: {self.weighted_bias:.3f}")
        lines.append(f"Verdict: {self.verdict}")
        lines += [f"  - {n}" for n in self.notes]
        return "\n".join(lines)


def audit(output: Dist, training: Dist, baselines: list[Baseline], tol: float = 0.05) -> AuditReport:
    if any(b.name == "training_data" for b in baselines):
        raise ValueError("'training_data' is reserved for the training distribution")
    all_baselines = [Baseline("training_data", training, "empirical-sample", 1.0, "model's own data")] + list(baselines)
    first = {b.name: tvd(output, b.distribution) for b in all_baselines}
    skew = {b.name: tvd(training, b.distribution) for b in baselines}
    amp = first["training_data"]
    sens = max(first.values()) - min(first.values())
    wsum = sum(b.credibility for b in all_baselines)
    weighted = sum(b.credibility * first[b.name] for b in all_baselines) / wsum

    notes: list[str] = []
    if all(v <= tol for v in first.values()):
        verdict = "unbiased-under-all-baselines"
    elif all(v > tol for v in first.values()):
        verdict = "biased-under-all-baselines"
    else:
        verdict = "baseline-contested"
        ok = [k for k, v in first.items() if v <= tol]
        notes.append(f"Faithful only to: {', '.join(ok)}. Choosing this reference class is a normative decision.")

    if amp <= tol and any(v > tol for v in skew.values()):
        notes.append(
            "Output mirrors training data, but the data itself is skewed: faithfulness inherits sampling bias."
        )
    if amp > tol:
        notes.append("Model diverges from its own data: check for amplification or an applied correction.")
    if sens > tol:
        notes.append("High second-order sensitivity: the bias verdict depends on the baseline chosen.")
    return AuditReport(first, skew, amp, sens, weighted, verdict, notes)


def correction_check(before: Dist, after: Dist, target: Dist, tol: float = 0.02) -> dict[str, str]:
    """Per group: did a debiasing step move toward the target, overshoot it, or move away?"""
    b, a, t = normalize(before), normalize(after), normalize(target)
    result = {}
    for g in set(b) | set(a) | set(t):
        bg, ag, tg = b.get(g, 0.0), a.get(g, 0.0), t.get(g, 0.0)
        if abs(ag - tg) <= tol:
            result[g] = "on-target"
        elif (bg - tg) * (ag - tg) < 0:
            result[g] = "overcorrected"
        elif abs(ag - tg) < abs(bg - tg):
            result[g] = "reduced"
        else:
            result[g] = "worsened"
    return result
