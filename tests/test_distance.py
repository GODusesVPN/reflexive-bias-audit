import math

import pytest

from rba import normalize, tvd


class TestNormalize:
    def test_sums_to_one(self):
        out = normalize({"a": 2, "b": 6})
        assert out == {"a": 0.25, "b": 0.75}
        assert math.isclose(sum(out.values()), 1.0)

    def test_accepts_counts(self):
        assert normalize({"a": 30, "b": 70}) == pytest.approx({"a": 0.3, "b": 0.7})

    @pytest.mark.parametrize("bad", [{}, {"a": 0}, {"a": 0, "b": 0}])
    def test_rejects_zero_mass(self, bad):
        with pytest.raises(ValueError, match="positive mass"):
            normalize(bad)

    def test_rejects_negative(self):
        with pytest.raises(ValueError, match="non-negative"):
            normalize({"a": 1.5, "b": -0.5})


class TestTVD:
    def test_identical_is_zero(self):
        p = {"a": 0.3, "b": 0.7}
        assert tvd(p, p) == 0.0

    def test_disjoint_is_one(self):
        assert tvd({"a": 1}, {"b": 1}) == pytest.approx(1.0)

    def test_known_value(self):
        assert tvd({"a": 0.5, "b": 0.5}, {"a": 0.8, "b": 0.2}) == pytest.approx(0.3)

    def test_symmetric(self):
        p, q = {"a": 0.1, "b": 0.9}, {"a": 0.6, "b": 0.3, "c": 0.1}
        assert tvd(p, q) == pytest.approx(tvd(q, p))

    def test_missing_keys_treated_as_zero(self):
        assert tvd({"a": 1.0}, {"a": 0.5, "b": 0.5}) == pytest.approx(0.5)

    def test_scale_invariant(self):
        assert tvd({"a": 1, "b": 3}, {"a": 0.25, "b": 0.75}) == pytest.approx(0.0)

    def test_triangle_inequality(self):
        p, q, r = {"a": 0.7, "b": 0.3}, {"a": 0.4, "b": 0.6}, {"a": 0.1, "b": 0.9}
        assert tvd(p, r) <= tvd(p, q) + tvd(q, r) + 1e-12
