"""Reflexive, baseline-relative bias auditing."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping

Dist = Mapping[str, float]


def normalize(d: Dist) -> Dict[str, float]:
    total = sum(d.values())
    if total <= 0:
        raise ValueError("distribution must have positive mass")
    return {k: v / total for k, v in d.items()}


def _align(p: Dist, q: Dist):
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


@dataclass
class AuditReport:
    first_order: Dict[str, float]
    data_skew: Dict[str, float]
    amplification: float
    baseline_sensitivity: float
    weighted_bias: float
    verdict: str
    notes: List[str] = field(default_factory=list)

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


def audit(output: Dist, training: Dist, baselines: List[Baseline], tol: float = 0.05) -> AuditReport:
    all_baselines = [Baseline("training_data", training, "empirical-sample", 1.0, "model's own data")] + list(baselines)
    first = {b.name: tvd(output, b.distribution) for b in all_baselines}
    skew = {b.name: tvd(training, b.distribution) for b in baselines}
    amp = first["training_data"]
    sens = max(first.values()) - min(first.values())
    wsum = sum(b.credibility for b in all_baselines)
    weighted = sum(b.credibility * first[b.name] for b in all_baselines) / wsum

    notes: List[str] = []
    if all(v <= tol for v in first.values()):
        verdict = "unbiased-under-all-baselines"
    elif all(v > tol for v in first.values()):
        verdict = "biased-under-all-baselines"
    else:
        verdict = "baseline-contested"
        ok = [k for k, v in first.items() if v <= tol]
        notes.append(f"Faithful only to: {', '.join(ok)}. Choosing this reference class is a normative decision.")

    if amp <= tol and any(v > tol for v in skew.values()):
        notes.append("Output mirrors training data, but the data itself is skewed: faithfulness inherits sampling bias.")
    if amp > tol:
        notes.append("Model diverges from its own data: check for amplification or an applied correction.")
    if sens > tol:
        notes.append("High second-order sensitivity: the bias verdict depends on the baseline chosen.")
    return AuditReport(first, skew, amp, sens, weighted, verdict, notes)


def correction_check(before: Dist, after: Dist, target: Dist, tol: float = 0.02) -> Dict[str, str]:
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
