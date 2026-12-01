"""Bayesian and cybernetic layers on a domain-neutral example. Illustrative numbers only."""

from rba import Baseline, bayesian_audit, critical_control, feedback_loop, requisite_variety

# A model produced 200 outputs across three categories.
output_counts = {"category_a": 130, "category_b": 50, "category_c": 20}
training = {"category_a": 0.60, "category_b": 0.28, "category_c": 0.12}

baselines = [
    Baseline(
        "served_population", {"category_a": 0.40, "category_b": 0.35, "category_c": 0.25}, "empirical-population", 0.7
    ),
    Baseline(
        "regional_census", {"category_a": 0.55, "category_b": 0.30, "category_c": 0.15}, "empirical-population", 0.7
    ),
    Baseline("parity", {"category_a": 1 / 3, "category_b": 1 / 3, "category_c": 1 / 3}, "normative", 0.4),
]

# Held-out evidence about who is actually served: updates which empirical baseline is credible.
evidence = {"category_a": 44, "category_b": 33, "category_c": 23}

print("=== Bayesian audit (with evidence) ===")
print(bayesian_audit(output_counts, baselines, evidence=evidence))

print("\n=== Bayesian audit (only 10 outputs, no evidence) ===")
print(bayesian_audit({"category_a": 6, "category_b": 3, "category_c": 1}, baselines))

target = baselines[0].distribution

print("\n=== Closed loop: outputs feed back into training, no correction ===")
print(feedback_loop(training, target, gain=1.3, feedback=0.5, control=0.0))

print("\n=== Closed loop: moderate correction ===")
print(feedback_loop(training, target, gain=1.3, feedback=0.5, control=0.6))

print("\n=== Closed loop: over-steering correction ===")
print(feedback_loop(training, target, gain=1.0, feedback=1.0, control=1.95))

c = critical_control(training, target, gain=1.3, feedback=0.5)
print(f"\nMinimum control strength for homeostasis: {c}")

print("\n=== Requisite variety ===")
print(requisite_variety({"category_a": 0.995, "category_b": 0.005}, target))
