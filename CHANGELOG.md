# Changelog

All notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-01

### Added
- `rba.bayes`, Bayesian epistemology layer: `posterior_bias()` (Dirichlet posterior and credible interval on the bias distance), `baseline_posterior()` (credibility as prior, updated by evidence; normative baselines exempt), `bayesian_audit()` (model-averaged verdict with reference-class entropy).
- `rba.systemics`, cybernetic systemics layer: `feedback_loop()` with gain, feedback and control and five regimes (homeostatic, converging, runaway, oscillating, stable-offset), `critical_control()`, `requisite_variety()` (Ashby), plus `sharpen()`, `steer()`, `mix()` helpers.
- `examples/bayes_systemics.py`, a domain-neutral walkthrough of both layers.

## [0.1.0] - 2026-11-30

### Added
- `audit()`: first-order distance per baseline, data skew, amplification, second-order baseline sensitivity, credibility-weighted bias and verdict.
- `correction_check()`: per-group on-target / reduced / overcorrected / worsened classification.
- Input validation for `Baseline` (kind, credibility, distribution) and reserved `training_data` name.
- Test suite, `pyproject.toml` packaging, type marker, CI (lint, type check, tests on Python 3.10-3.14).
