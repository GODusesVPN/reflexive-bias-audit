# reflexive-bias-audit

[![CI](https://github.com/GODusesVPN/reflexive-bias-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/GODusesVPN/reflexive-bias-audit/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A small Python toolkit for **reflexive, baseline-relative bias epistemology**.

Most bias checks ask one question: *does the output deviate from a baseline?*
This toolkit also asks the second-order question: *is the choice of baseline itself biased, and does the verdict change if we change it?*

## The problem

An LLM produces mostly images of white people. Is that bias?

- Against its **training data** (also mostly white): no, the output is faithful.
- Against the **world population**: yes, it is biased.
- Against a **normative parity target**: yes, by design choice.

The verdict depends on the reference class. Calling the output "unbiased" because it mirrors the training data quietly inherits the sampling bias of the data. Calling a correction "bias reduction" can hide overcorrection. This is a **bias of the bias measurement**.

## Layers

| Layer | Question | Metric |
|---|---|---|
| First-order | How far is the output from each baseline? | Total variation distance per baseline |
| Data layer | How far is the training data from the other baselines? | Data skew |
| Amplification | Did the model exaggerate the data's skew? | Output-vs-data distance |
| Second-order | How much does the verdict depend on the baseline chosen? | Baseline sensitivity (max - min distance) |
| Correction check | Did a debiasing step overshoot its target? | Per-group overshoot detection |
| Bayesian | How certain is the verdict, and which baseline does evidence support? | Posterior bias, posterior baseline weights |
| Cybernetic | What happens when outputs feed back into training and corrections steer the loop? | Loop regime, critical control, requisite variety |

## Verdicts

- `unbiased-under-all-baselines`
- `biased-under-all-baselines`
- `baseline-contested`: faithful to some reference classes, biased under others. The verdict is a normative choice that must be justified explicitly.

## Installation

```bash
pip install git+https://github.com/GODusesVPN/reflexive-bias-audit.git
```

No runtime dependencies. Requires Python 3.10+.

## Usage

```bash
python example.py
```

```python
from rba import Baseline, audit

report = audit(
    output={"white": 0.85, "black": 0.05, "asian": 0.05, "other": 0.05},
    training={"white": 0.80, "black": 0.07, "asian": 0.08, "other": 0.05},
    baselines=[
        Baseline(
            "world_population",
            {"white": 0.16, "black": 0.17, "asian": 0.60, "other": 0.07},
            "empirical-population",
            credibility=0.8,
        ),
        Baseline("parity", {"white": 0.25, "black": 0.25, "asian": 0.25, "other": 0.25}, "normative", credibility=0.5),
    ],
)
print(report)
```

Numbers in the example are illustrative, not empirical estimates.

## Bayesian epistemology layer (`rba.bayes`)

The first-order audit treats the output and the baseline weights as fixed numbers. This layer treats them as beliefs.

| Question | Function | Idea |
|---|---|---|
| How sure are we that the output is biased, given a finite sample? | `posterior_bias()` | Dirichlet posterior over the output, credible interval on the distance, P(bias > tol) |
| Which reference class does the evidence support? | `baseline_posterior()` | `credibility` is a prior; held-out evidence updates it via multinomial likelihood |
| What is the verdict once both uncertainties are combined? | `bayesian_audit()` | Model-averaged bias across baselines, reference-class entropy, verdict |

Verdicts: `credibly-biased`, `credibly-unbiased`, `undetermined`.

Normative baselines are never updated by evidence: data about what *is* cannot confirm a claim about what *ought* to be. Their prior weight is carried through and reported, so the is/ought line stays visible.

```python
from rba import Baseline, bayesian_audit

report = bayesian_audit(
    output_counts={"category_a": 130, "category_b": 50, "category_c": 20},
    baselines=[
        Baseline(
            "served_population",
            {"category_a": 0.40, "category_b": 0.35, "category_c": 0.25},
            "empirical-population",
            0.7,
        ),
        Baseline(
            "regional_census", {"category_a": 0.55, "category_b": 0.30, "category_c": 0.15}, "empirical-population", 0.7
        ),
        Baseline("parity", {"category_a": 1, "category_b": 1, "category_c": 1}, "normative", 0.4),
    ],
    evidence={"category_a": 44, "category_b": 33, "category_c": 23},
)
print(report)
```

## Cybernetic systemics layer (`rba.systemics`)

A one-shot audit treats the model as an open system. In deployment the loop is closed: outputs re-enter future training data, and the auditor's correction acts as a controller on the system it observes (second-order cybernetics: the observer is part of the system).

| Parameter | Meaning |
|---|---|
| `gain` | > 1 the model sharpens majorities, < 1 it flattens toward uniform |
| `feedback` | share of the next generation's training data taken from model output |
| `control` | correction strength toward a target: 0 none, 1 snap to target, up to 2 overshoot |

`feedback_loop()` simulates the generations and classifies the regime:

- `homeostatic`: negative feedback holds the system within tolerance of the target
- `converging`: moving toward the target, not there yet
- `runaway`: positive feedback amplifies the skew each generation
- `oscillating`: the correction over-steers back and forth across the target
- `stable-offset`: a self-maintaining fixed point away from the target

`critical_control()` finds the smallest correction strength that makes the loop homeostatic. `requisite_variety()` applies Ashby's law: an output can only serve a reference population if it carries comparable categorical variety, and it lists groups that have effectively disappeared.

```python
from rba import feedback_loop, critical_control

training = {"category_a": 0.60, "category_b": 0.28, "category_c": 0.12}
target = {"category_a": 0.40, "category_b": 0.35, "category_c": 0.25}

print(feedback_loop(training, target, gain=1.3, feedback=0.5, control=0.0))  # runaway
print(critical_control(training, target, gain=1.3, feedback=0.5))  # 0.46
```

Full walkthrough: `python examples/bayes_systemics.py`.

## Design principle

No baseline is neutral. Each baseline carries a `kind`, a `credibility` weight and a `rationale`, so the choice of reference class becomes an auditable, documented decision instead of a hidden assumption.

## Input validation

- Distributions must be non-negative with positive total mass; raw counts are accepted and normalized.
- `Baseline.kind` must be `empirical-sample`, `empirical-population` or `normative`.
- `credibility` must be non-negative.
- The name `training_data` is reserved for the training distribution.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest --cov          # tests, 95% coverage floor
ruff check . && ruff format --check .
mypy                  # strict type check
python -m build       # sdist + wheel
```

CI runs lint, type check and tests on Python 3.10 to 3.14 for every push and pull request.
See [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

[MIT](LICENSE)
