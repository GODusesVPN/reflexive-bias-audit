# Changelog

All notable changes follow [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-30

### Added
- `audit()`: first-order distance per baseline, data skew, amplification, second-order baseline sensitivity, credibility-weighted bias and verdict.
- `correction_check()`: per-group on-target / reduced / overcorrected / worsened classification.
- Input validation for `Baseline` (kind, credibility, distribution) and reserved `training_data` name.
- Test suite, `pyproject.toml` packaging, type marker, CI (lint, type check, tests on Python 3.10-3.14).
