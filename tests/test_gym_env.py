import math
import numpy as np
import pytest

from sim.env import Observation
from sim.gym_env import obs_to_array, RobotGymEnv, IN_DIM, LIDAR_MAX, LASER_MAX, VEL_MAX, ANG_VEL_MAX, NUM_LIDAR_RAYS


def _make_obs(
    lidar_dist=100.0,
    laser_dist=50.0,
    vx=0.0,
    vy=0.0,
    av=0.0,
    angle=0.0,
) -> Observation:
    return Observation(
        x=300.0, y=300.0, angle=angle,
        vx=vx, vy=vy, angular_velocity=av,
        laser_distance=laser_dist,
        lidar=[(i * 0.1, lidar_dist) for i in range(NUM_LIDAR_RAYS)],
    )


@pytest.fixture
def gym_env():
    env = RobotGymEnv(render_mode=None)
    yield env
    env.close()


class TestObsToArray:
    def test_output_shape(self):
        obs = _make_obs()
        arr = obs_to_array(obs)
        assert arr.shape == (IN_DIM,)

    def test_dtype_float32(self):
        obs = _make_obs()
        arr = obs_to_array(obs)
        assert arr.dtype == np.float32

    def test_lidar_normalization(self):
        obs = _make_obs(lidar_dist=LIDAR_MAX)
        arr = obs_to_array(obs)
        assert np.allclose(arr[:NUM_LIDAR_RAYS], 1.0)

    def test_lidar_none_becomes_one(self):
        obs = Observation(
            x=0, y=0, angle=0, vx=0, vy=0, angular_velocity=0,
            laser_distance=None,
            lidar=[(i * 0.1, None) for i in range(NUM_LIDAR_RAYS)],
        )
        arr = obs_to_array(obs)
        assert np.allclose(arr[:NUM_LIDAR_RAYS], 1.0)

    def test_laser_normalization(self):
        obs = _make_obs(laser_dist=LASER_MAX)
        arr = obs_to_array(obs)
        assert arr[NUM_LIDAR_RAYS] == pytest.approx(1.0)

    def test_laser_none_becomes_one(self):
        obs = _make_obs()
        obs = Observation(
            x=0, y=0, angle=0, vx=0, vy=0, angular_velocity=0,
            laser_distance=None,
            lidar=[(i * 0.1, 100.0) for i in range(NUM_LIDAR_RAYS)],
        )
        arr = obs_to_array(obs)
        assert arr[NUM_LIDAR_RAYS] == pytest.approx(1.0)

    def test_velocity_normalized(self):
        obs = _make_obs(vx=VEL_MAX, vy=0.0)
        arr = obs_to_array(obs)
        assert arr[NUM_LIDAR_RAYS + 1] == pytest.approx(1.0)

    def test_velocity_clipped_at_1(self):
        obs = _make_obs(vx=2 * VEL_MAX)
        arr = obs_to_array(obs)
        assert arr[NUM_LIDAR_RAYS + 1] == pytest.approx(1.0)

    def test_angular_velocity_normalized(self):
        obs = _make_obs(av=ANG_VEL_MAX)
        arr = obs_to_array(obs)
        assert arr[NUM_LIDAR_RAYS + 3] == pytest.approx(1.0)


class TestReward:
    def setup_method(self):
        self._env = RobotGymEnv(render_mode=None)

    def teardown_method(self):
        self._env.close()

    def test_collision_gives_minus_ten(self):
        obs = _make_obs()
        reward = self._env._reward(obs, collided=True)
        assert reward == pytest.approx(-10.0)

    def test_forward_motion_gives_positive_reward(self):
        # Robot faces right (angle=0), moving right (vx>0), no obstacles nearby
        obs = _make_obs(vx=VEL_MAX, angle=0.0, lidar_dist=LIDAR_MAX)
        reward = self._env._reward(obs, collided=False)
        assert reward > 0.0

    def test_backward_motion_gives_negative_reward(self):
        # Robot faces right (angle=0), moving left (vx<0) → negative forward speed
        obs = _make_obs(vx=-VEL_MAX, angle=0.0)
        reward = self._env._reward(obs, collided=False)
        assert reward < 0.0

    def test_reward_clipped_to_minus_one_plus_one(self):
        obs = _make_obs(vx=10 * VEL_MAX, angle=0.0)
        reward = self._env._reward(obs, collided=False)
        # base is clipped to 1.0; circle_penalty >= 0, so result <= 1.0
        assert reward <= 1.0

    def test_standing_still_gives_step_penalty(self):
        from sim.gym_env import STEP_PENALTY
        obs = _make_obs(vx=0.0, vy=0.0, av=0.0)
        reward = self._env._reward(obs, collided=False)
        assert reward == pytest.approx(-STEP_PENALTY)

    def test_single_turn_no_significant_penalty(self):
        # One step of turning should barely affect the EMA (alpha=0.1)
        obs = _make_obs(vx=VEL_MAX, av=ANG_VEL_MAX, angle=0.0)
        reward_with_turn = self._env._reward(obs, collided=False)
        self._env._av_ema = 0.0  # reset EMA
        reward_straight = self._env._reward(_make_obs(vx=VEL_MAX, angle=0.0), collided=False)
        # After just one turn step the penalty should be small (< 5% of base reward)
        assert abs(reward_with_turn - reward_straight) < 0.05

    def test_sustained_circle_penalised(self):
        # Simulate many steps of constant turning to build up the EMA
        obs_circle = _make_obs(vx=VEL_MAX, av=ANG_VEL_MAX, angle=0.0)
        for _ in range(50):
            self._env._reward(obs_circle, collided=False)
        reward_circle = self._env._reward(obs_circle, collided=False)

        self._env._av_ema = 0.0
        reward_straight = self._env._reward(_make_obs(vx=VEL_MAX, angle=0.0), collided=False)

        assert reward_circle < reward_straight

    def test_ema_resets_on_env_reset(self):
        obs = _make_obs(av=ANG_VEL_MAX)
        for _ in range(30):
            self._env._reward(obs, collided=False)
        assert abs(self._env._av_ema) > 0.1  # EMA has built up
        self._env.reset()
        assert self._env._av_ema == pytest.approx(0.0)

    def test_circle_penalty_symmetric(self):
        # Same magnitude of turning left vs right should give equal penalty
        self._env._av_ema = 0.0
        obs_left = _make_obs(vx=0.0, av=ANG_VEL_MAX)
        r_left = self._env._reward(obs_left, collided=False)

        self._env._av_ema = 0.0
        obs_right = _make_obs(vx=0.0, av=-ANG_VEL_MAX)
        r_right = self._env._reward(obs_right, collided=False)

        assert r_left == pytest.approx(r_right, abs=1e-6)


class TestRobotGymEnv:
    def test_reset_returns_correct_shape(self, gym_env):
        obs, info = gym_env.reset()
        assert obs.shape == (IN_DIM,)

    def test_reset_obs_dtype(self, gym_env):
        obs, _ = gym_env.reset()
        assert obs.dtype == np.float32

    def test_step_returns_correct_obs_shape(self, gym_env):
        gym_env.reset()
        obs, reward, terminated, truncated, info = gym_env.step(np.zeros(2, dtype=np.float32))
        assert obs.shape == (IN_DIM,)

    def test_step_reward_is_float(self, gym_env):
        gym_env.reset()
        _, reward, _, _, _ = gym_env.step(np.zeros(2, dtype=np.float32))
        assert isinstance(reward, float)

    def test_step_count_truncates_episode(self):
        env = RobotGymEnv(render_mode=None, max_steps=3)
        env.reset()
        action = np.zeros(2, dtype=np.float32)
        truncated = False
        for _ in range(3):
            _, _, _, truncated, _ = env.step(action)
        assert truncated is True
        env.close()

    def test_observation_space_shape_and_dtype(self, gym_env):
        # The declared observation space has the right shape and dtype.
        space = gym_env.observation_space
        assert space.shape == (IN_DIM,)
        assert space.dtype == np.float32


class TestRobotGymEnvRandomSpawn:
    def test_random_spawn_enabled_by_default(self):
        env = RobotGymEnv(render_mode=None)
        assert env._env._random_spawn is True
        env.close()

    def test_random_spawn_can_be_disabled(self):
        env = RobotGymEnv(render_mode=None, random_spawn=False)
        assert env._env._random_spawn is False
        env.close()

    def test_disabled_random_spawn_uses_fixed_position(self):
        env = RobotGymEnv(render_mode=None, random_spawn=False)
        positions = set()
        for _ in range(5):
            env.reset()
            x, y = env._env._robot.body.position
            positions.add((round(x, 1), round(y, 1)))
        assert len(positions) == 1
        env.close()

    def test_random_spawn_produces_varied_positions(self):
        env = RobotGymEnv(render_mode=None, random_spawn=True)
        positions = set()
        for _ in range(10):
            env.reset()
            x, y = env._env._robot.body.position
            positions.add((round(x), round(y)))
        assert len(positions) > 1
        env.close()
