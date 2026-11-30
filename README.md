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

## Two layers

| Layer | Question | Metric |
|---|---|---|
| First-order | How far is the output from each baseline? | Total variation distance per baseline |
| Data layer | How far is the training data from the other baselines? | Data skew |
| Amplification | Did the model exaggerate the data's skew? | Output-vs-data distance |
| Second-order | How much does the verdict depend on the baseline chosen? | Baseline sensitivity (max - min distance) |
| Correction check | Did a debiasing step overshoot its target? | Per-group overshoot detection |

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
