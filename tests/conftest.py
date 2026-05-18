import os

# Prevent pygame from opening a display window during tests
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest
from sim.env import RobotEnv


@pytest.fixture
def headless_env():
    env = RobotEnv(headless=True)
    yield env
    env.close()
