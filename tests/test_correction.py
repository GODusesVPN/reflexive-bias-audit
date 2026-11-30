import pytest

from rba import correction_check

TARGET = {"a": 0.5, "b": 0.5}


@pytest.mark.parametrize(
    ("before", "after", "expected_a"),
    [
        ({"a": 0.9, "b": 0.1}, {"a": 0.51, "b": 0.49}, "on-target"),
        ({"a": 0.9, "b": 0.1}, {"a": 0.7, "b": 0.3}, "reduced"),
        ({"a": 0.9, "b": 0.1}, {"a": 0.2, "b": 0.8}, "overcorrected"),
        ({"a": 0.7, "b": 0.3}, {"a": 0.9, "b": 0.1}, "worsened"),
    ],
)
def test_statuses(before, after, expected_a):
    assert correction_check(before, after, TARGET)["a"] == expected_a


def test_covers_union_of_groups():
    out = correction_check({"a": 1.0}, {"b": 1.0}, {"c": 1.0})
    assert set(out) == {"a", "b", "c"}


def test_new_group_overshoot():
    # group absent before and target, introduced after: moved away
    out = correction_check({"a": 1.0}, {"a": 0.5, "x": 0.5}, {"a": 1.0})
    assert out["x"] == "worsened"


def test_example_scenario_overcorrects():
    output = {"white": 0.82, "black": 0.06, "asian": 0.07, "other": 0.05}
    debiased = {"white": 0.10, "black": 0.30, "asian": 0.40, "other": 0.20}
    world = {"white": 0.16, "black": 0.17, "asian": 0.60, "other": 0.07}
    out = correction_check(output, debiased, world)
    assert out["white"] == "overcorrected"
    assert out["black"] == "overcorrected"
    assert out["asian"] == "reduced"
    assert out["other"] == "overcorrected"
