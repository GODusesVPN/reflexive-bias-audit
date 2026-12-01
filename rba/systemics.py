"""Cybernetic systemics layer.

A one-shot audit treats the model as an open system: data in, output out. In deployment the loop
is closed. Outputs become future training data, and the auditor's correction acts as a controller
on the system it observes (second-order cybernetics: the observer is part of the system).

This module models that loop with three quantities:

- ``gain``: how strongly the model sharpens (> 1) or flattens (< 1) the distribution it learned.
- ``feedback``: the share of the next generation's training data that comes from model output.
- ``control``: how strongly a correction step pulls each output toward a target distribution
  (0 = none, 1 = snap to target, up to 2 = overshoot, i.e. overcorrection).

It also provides Ashby's law of requisite variety as a check on whether the output still carries
enough categorical variety to represent the reference it is meant to serve.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from .core import Dist, normalize, tvd


def sharpen(d: Dist, gain: float) -> dict[str, float]:
    """Power-transform a distribution: gain > 1 amplifies majorities, gain < 1 flattens toward uniform."""
    if gain < 0:
        raise ValueError("gain must be non-negative")
    p = normalize(d)
    raised = {k: (v**gain if v > 0 else 0.0) for k, v in p.items()}
    return normalize(raised)


def steer(output: Dist, target: Dist, control: float) -> dict[str, float]:
    """Controller step: move ``output`` toward ``target`` by ``control``.

    ``control`` in [0, 1] interpolates; values in (1, 2] overshoot past the target (overcorrection).
    Negative mass from overshoot is clipped and the result renormalized.
    """
    if not 0 <= control <= 2:
        raise ValueError("control must be in [0, 2]")
    a, b = normalize(output), normalize(target)
    keys = set(a) | set(b)
    raw = {k: max(0.0, a.get(k, 0.0) + control * (b.get(k, 0.0) - a.get(k, 0.0))) for k in keys}
    return normalize(raw)


def mix(p: Dist, q: Dist, weight: float) -> dict[str, float]:
    """Convex combination (1 - weight) * p + weight * q."""
    if not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    a, b = normalize(p), normalize(q)
    keys = set(a) | set(b)
    return {k: (1 - weight) * a.get(k, 0.0) + weight * b.get(k, 0.0) for k in keys}


@dataclass
class LoopTrace:
    training: list[dict[str, float]]
    output: list[dict[str, float]]
    error: list[float]
    regime: str
    notes: list[str] = field(default_factory=list)

    @property
    def final_error(self) -> float:
        return self.error[-1]

    def __str__(self) -> str:
        lines = [f"Generations: {len(self.error) - 1}"]
        step = max(1, (len(self.error) - 1) // 5)
        for i in range(0, len(self.error), step):
            lines.append(f"  gen {i:<4} distance to target {self.error[i]:.3f}")
        if (len(self.error) - 1) % step:
            lines.append(f"  gen {len(self.error) - 1:<4} distance to target {self.error[-1]:.3f}")
        lines.append(f"Regime: {self.regime}")
        lines += [f"  - {n}" for n in self.notes]
        return "\n".join(lines)


def feedback_loop(
    training: Dist,
    target: Dist,
    gain: float = 1.0,
    feedback: float = 0.5,
    control: float = 0.0,
    generations: int = 20,
    tol: float = 0.05,
) -> LoopTrace:
    """Simulate a closed training loop.

    Each generation: the model learns the current data and sharpens it by ``gain``; a controller
    pulls that output toward ``target`` with strength ``control``; a ``feedback`` share of the next
    training set is replaced by this output.

    Regimes:
    - ``homeostatic``: stays within ``tol`` of the target from some point on.
    - ``converging``: distance to target shrinks steadily but has not reached tolerance.
    - ``runaway``: distance to target grows (positive feedback dominates).
    - ``oscillating``: distance alternates direction (controller over-steers, typically control > 1).
    - ``stable-offset``: settles at a fixed point away from the target.
    """
    if generations < 1:
        raise ValueError("generations must be at least 1")
    data = normalize(training)
    tgt = normalize(target)
    trainings = [data]
    outputs: list[dict[str, float]] = []
    errors: list[float] = []
    for _ in range(generations):
        out = steer(sharpen(data, gain), tgt, control)
        outputs.append(out)
        errors.append(tvd(out, tgt))
        data = mix(data, out, feedback)
        trainings.append(data)
    out = steer(sharpen(data, gain), tgt, control)
    outputs.append(out)
    errors.append(tvd(out, tgt))
    regime, notes = _classify(errors, outputs, tgt, tol)
    return LoopTrace(trainings, outputs, errors, regime, notes)


def _crossings(outputs: list[dict[str, float]], target: Mapping[str, float]) -> int:
    """Count generations where the deviation from target flips direction (overshoot across the target)."""
    keys = set(target).union(*outputs)
    devs = [{k: o.get(k, 0.0) - target.get(k, 0.0) for k in keys} for o in outputs]
    return sum(1 for a, b in zip(devs, devs[1:], strict=False) if sum(a[k] * b[k] for k in keys) < 0)


def _classify(
    errors: list[float], outputs: list[dict[str, float]], target: Mapping[str, float], tol: float, eps: float = 1e-4
) -> tuple[str, list[str]]:
    crossings = _crossings(outputs, target)
    notes: list[str] = []
    tail = errors[len(errors) // 2 :]
    if all(e <= tol for e in tail):
        regime = "homeostatic"
        notes.append("Negative feedback holds the system near its target.")
    elif crossings >= max(2, (len(errors) - 1) // 3):
        regime = "oscillating"
        notes.append("Output overshoots the target back and forth: the correction over-steers; reduce control.")
    elif errors[-1] > errors[0] + eps:
        regime = "runaway"
        notes.append("Positive feedback: model outputs re-entering the data amplify the skew each generation.")
    elif abs(errors[-1] - errors[-2]) <= eps:
        regime = "stable-offset"
        notes.append("System settles at a fixed point away from the target: a persistent, self-maintaining bias.")
    else:
        regime = "converging"
        notes.append("Distance is shrinking but tolerance is not yet reached.")
    if crossings and regime != "oscillating":
        notes.append(f"Damped overcorrection: output crossed the target {crossings} time(s) while settling.")
    return regime, notes


def critical_control(
    training: Dist,
    target: Dist,
    gain: float,
    feedback: float = 0.5,
    generations: int = 30,
    tol: float = 0.05,
    resolution: int = 50,
) -> float | None:
    """Smallest control strength (on a grid) that makes the loop homeostatic, or None if none does."""
    for i in range(resolution + 1):
        c = i / resolution
        if feedback_loop(training, target, gain, feedback, c, generations, tol).regime == "homeostatic":
            return c
    return None


def _entropy(d: Dist) -> float:
    p = normalize(d)
    return -sum(v * math.log(v) for v in p.values() if v > 0)


@dataclass(frozen=True)
class VarietyReport:
    output_entropy: float
    reference_entropy: float
    ratio: float
    missing: tuple[str, ...]
    sufficient: bool

    def __str__(self) -> str:
        lines = [
            f"Output entropy: {self.output_entropy:.3f}",
            f"Reference entropy: {self.reference_entropy:.3f}",
            f"Variety ratio: {self.ratio:.2f}",
            f"Missing groups: {', '.join(self.missing) or 'none'}",
            f"Requisite variety: {'sufficient' if self.sufficient else 'insufficient'}",
        ]
        return "\n".join(lines)


def requisite_variety(output: Dist, reference: Dist, floor: float = 0.01, min_ratio: float = 0.8) -> VarietyReport:
    """Ashby's law of requisite variety applied to categorical coverage.

    A regulator (here: the model serving a population) can only match the variety it is exposed to
    if it carries at least as much variety itself. ``ratio`` compares output entropy to reference
    entropy; ``missing`` lists groups present in the reference but below ``floor`` in the output.
    """
    out, ref = normalize(output), normalize(reference)
    h_out, h_ref = _entropy(out), _entropy(ref)
    ratio = h_out / h_ref if h_ref > 0 else 1.0
    missing = tuple(sorted(k for k, v in ref.items() if v >= floor and out.get(k, 0.0) < floor))
    return VarietyReport(h_out, h_ref, ratio, missing, ratio >= min_ratio and not missing)
