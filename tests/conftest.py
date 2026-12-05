import numpy as np
import pytest

from jointlab.robot.model import three_link_arm, two_link_leg


@pytest.fixture
def leg():
    return two_link_leg()


@pytest.fixture
def arm():
    return three_link_arm()


@pytest.fixture
def rng():
    return np.random.default_rng(42)
