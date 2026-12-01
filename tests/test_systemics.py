import pytest

from rba import LoopTrace, critical_control, feedback_loop, mix, requisite_variety, sharpen, steer

TRAIN = {"a": 0.6, "b": 0.3, "c": 0.1}
TARGET = {"a": 1, "b": 1, "c": 1}


def test_sharpen_amplifies_and_flattens():
    assert sharpen(TRAIN, 2)["a"] > TRAIN["a"]
    assert sharpen(TRAIN, 0.5)["a"] < TRAIN["a"]
    assert sharpen(TRAIN, 1) == pytest.approx(TRAIN)
    assert sharpen({"a": 1, "b": 0}, 2) == {"a": 1.0, "b": 0.0}
    with pytest.raises(ValueError, match="gain"):
        sharpen(TRAIN, -1)


def test_mix_and_steer():
    assert mix({"a": 1}, {"b": 1}, 0.25) == pytest.approx({"a": 0.75, "b": 0.25})
    with pytest.raises(ValueError, match="weight"):
        mix(TRAIN, TARGET, 1.5)
    assert steer({"a": 1}, {"a": 1, "b": 1}, 1.0) == pytest.approx({"a": 0.5, "b": 0.5})
    over = steer({"a": 0.8, "b": 0.2}, {"a": 0.5, "b": 0.5}, 2.0)
    assert over["a"] < 0.5  # overshoot past target
    assert steer({"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}, 2.0) == {"a": 0.0, "b": 1.0}  # clipped
    with pytest.raises(ValueError, match="control"):
        steer(TRAIN, TARGET, 2.5)


@pytest.mark.parametrize(
    "gain, feedback, control, regime",
    [
        (1.5, 0.5, 0.0, "runaway"),
        (1.5, 0.5, 0.6, "homeostatic"),
        (1.0, 0.0, 0.0, "stable-offset"),
        (1.0, 0.5, 0.1, "converging"),
        (1.0, 1.0, 1.95, "oscillating"),
    ],
)
def test_feedback_loop_regimes(gain, feedback, control, regime):
    r = feedback_loop(TRAIN, TARGET, gain, feedback, control, generations=20)
    assert isinstance(r, LoopTrace)
    assert r.regime == regime
    assert len(r.error) == 21 and len(r.output) == 21 and len(r.training) == 21
    assert f"Regime: {regime}" in str(r)


def test_feedback_loop_notes_partial_overcorrection():
    r = feedback_loop(TRAIN, TARGET, gain=1.0, feedback=0.8, control=1.8)
    assert r.regime == "homeostatic"
    assert any("Damped overcorrection" in n for n in r.notes)
    assert r.final_error <= 0.05


def test_feedback_loop_str_includes_last_generation():
    s = str(feedback_loop(TRAIN, TARGET, generations=7))
    assert "gen 7" in s


def test_feedback_loop_validation():
    with pytest.raises(ValueError, match="generations"):
        feedback_loop(TRAIN, TARGET, generations=0)


def test_critical_control():
    c = critical_control(TRAIN, TARGET, gain=1.5)
    assert c is not None and 0 < c < 1
    assert feedback_loop(TRAIN, TARGET, 1.5, 0.5, c, 30).regime == "homeostatic"
    assert critical_control(TRAIN, TARGET, gain=1.5, tol=-1.0, resolution=2) is None


def test_requisite_variety():
    poor = requisite_variety({"a": 0.995, "b": 0.005}, TRAIN)
    assert not poor.sufficient
    assert poor.missing == ("b", "c")
    assert "insufficient" in str(poor)
    rich = requisite_variety(TRAIN, TRAIN)
    assert rich.sufficient and rich.ratio == pytest.approx(1.0)
    assert "Missing groups: none" in str(rich)
    assert requisite_variety({"a": 1}, {"a": 1}).ratio == 1.0
