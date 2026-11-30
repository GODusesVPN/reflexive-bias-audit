"""Illustrative numbers only, not empirical estimates."""

from rba import Baseline, audit, correction_check

training = {"white": 0.80, "black": 0.07, "asian": 0.08, "other": 0.05}
output = {"white": 0.82, "black": 0.06, "asian": 0.07, "other": 0.05}

baselines = [
    Baseline(
        "world_population",
        {"white": 0.16, "black": 0.17, "asian": 0.60, "other": 0.07},
        "empirical-population",
        credibility=0.8,
        rationale="global user base",
    ),
    Baseline(
        "local_population",
        {"white": 0.70, "black": 0.10, "asian": 0.10, "other": 0.10},
        "empirical-population",
        credibility=0.6,
        rationale="deployment region",
    ),
    Baseline(
        "parity",
        {"white": 0.25, "black": 0.25, "asian": 0.25, "other": 0.25},
        "normative",
        credibility=0.5,
        rationale="equal representation policy",
    ),
]

print("=== Audit: raw model ===")
print(audit(output, training, baselines))

debiased = {"white": 0.10, "black": 0.30, "asian": 0.40, "other": 0.20}
print("\n=== Correction check vs world_population ===")
for group, status in sorted(correction_check(output, debiased, baselines[0].distribution).items()):
    print(f"  {group:<8} {status}")
