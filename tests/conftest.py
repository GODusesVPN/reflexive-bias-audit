import pytest

from rba import Baseline


@pytest.fixture
def training():
    return {"white": 0.80, "black": 0.07, "asian": 0.08, "other": 0.05}


@pytest.fixture
def world():
    return Baseline(
        "world_population",
        {"white": 0.16, "black": 0.17, "asian": 0.60, "other": 0.07},
        "empirical-population",
        credibility=0.8,
    )


@pytest.fixture
def parity():
    return Baseline(
        "parity", {"white": 0.25, "black": 0.25, "asian": 0.25, "other": 0.25}, "normative", credibility=0.5
    )
