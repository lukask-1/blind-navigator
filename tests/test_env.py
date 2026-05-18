import pymunk
import pytest

from sim.env import RobotEnv, Action, Observation
from sim.robot import ROBOT_W, ROBOT_H
from sim.world import WALL_THICKNESS


@pytest.fixture
def env():
    e = RobotEnv(headless=True)
    yield e
    e.close()


class TestRobotEnvReset:
    def test_returns_observation(self, env):
        obs = env.reset()
        assert isinstance(obs, Observation)

    def test_position_at_configured_spawn(self, env):
        from sim.env import _load_spawn
        expected_x, expected_y = _load_spawn()
        obs = env.reset()
        assert abs(obs.x - expected_x) < 1.0
        assert abs(obs.y - expected_y) < 1.0

    def test_velocity_zeroed(self, env):
        obs = env.reset()
        assert obs.vx == pytest.approx(0.0)
        assert obs.vy == pytest.approx(0.0)
        assert obs.angular_velocity == pytest.approx(0.0)

    def test_angle_zeroed(self, env):
        obs = env.reset()
        assert obs.angle == pytest.approx(0.0)

    def test_lidar_has_72_readings(self, env):
        obs = env.reset()
        assert len(obs.lidar) == 72

    def test_custom_spawn_position(self):
        env = RobotEnv(headless=True, spawn=(123.0, 456.0))
        obs = env.reset()
        assert abs(obs.x - 123.0) < 1.0
        assert abs(obs.y - 456.0) < 1.0
        env.close()


class TestRobotEnvStep:
    def test_returns_observation(self, env):
        env.reset()
        obs = env.step(Action(forward=1.0, turn=0.0))
        assert isinstance(obs, Observation)

    def test_lidar_has_72_readings(self, env):
        env.reset()
        obs = env.step(Action())
        assert len(obs.lidar) == 72

    def test_out_of_range_action_clamped_no_error(self, env):
        env.reset()
        obs = env.step(Action(forward=10.0, turn=-10.0))
        assert isinstance(obs, Observation)

    def test_forward_action_moves_robot(self, env):
        obs0 = env.reset()
        # Pymunk uses explicit Euler: position updates with old velocity, then force
        # updates velocity. So the first step from rest changes velocity but not position.
        obs1 = env.step(Action(forward=1.0, turn=0.0))
        assert obs1.vx > obs0.vx
        # After the second step the previously accumulated velocity moves the robot.
        obs2 = env.step(Action(forward=1.0, turn=0.0))
        assert obs2.x > obs0.x

    def test_collided_flag_cleared_at_step_start(self, env):
        env.reset()
        env.collided = True
        env.step(Action())
        # Flag is reset at the start of each step
        assert env.collided is False

    def test_collided_false_after_reset(self, env):
        env.reset()
        assert env.collided is False

    def test_zero_action_observation_fields_are_floats(self, env):
        env.reset()
        obs = env.step(Action())
        assert isinstance(obs.x, float)
        assert isinstance(obs.y, float)
        assert isinstance(obs.angle, float)
        assert isinstance(obs.vx, float)
        assert isinstance(obs.vy, float)
        assert isinstance(obs.angular_velocity, float)

    def test_laser_distance_is_float_or_none(self, env):
        env.reset()
        obs = env.step(Action())
        assert obs.laser_distance is None or isinstance(obs.laser_distance, float)


class TestRobotEnvRandomSpawn:
    @pytest.fixture
    def random_env(self):
        e = RobotEnv(headless=True, random_spawn=True)
        yield e
        e.close()

    def test_spawn_within_world_bounds(self, random_env):
        margin = WALL_THICKNESS + max(ROBOT_W, ROBOT_H)
        for _ in range(20):
            obs = random_env.reset()
            assert margin <= obs.x <= random_env.width - margin
            assert margin <= obs.y <= random_env.height - margin

    def test_spawn_not_overlapping_obstacle(self, random_env):
        for _ in range(20):
            obs = random_env.reset()
            temp_body = pymunk.Body(body_type=pymunk.Body.STATIC)
            temp_body.position = (obs.x, obs.y)
            temp_body.angle = obs.angle
            temp_shape = pymunk.Poly.create_box(temp_body, (ROBOT_W, ROBOT_H))
            hits = [
                h for h in random_env._world.space.shape_query(temp_shape)
                if h.shape is not random_env._robot.shape
            ]
            assert len(hits) == 0, f"Robot spawned inside an obstacle at ({obs.x:.1f}, {obs.y:.1f})"

    def test_multiple_resets_give_different_positions(self, random_env):
        positions = {(round(random_env.reset().x), round(random_env.reset().y)) for _ in range(5)}
        assert len(positions) > 1

    def test_velocity_zeroed_on_random_spawn(self, random_env):
        obs = random_env.reset()
        assert obs.vx == pytest.approx(0.0)
        assert obs.vy == pytest.approx(0.0)
        assert obs.angular_velocity == pytest.approx(0.0)

    def test_angle_varies_across_resets(self, random_env):
        angles = {random_env.reset().angle for _ in range(10)}
        assert len(angles) > 1

    def test_fixed_spawn_unaffected(self):
        env = RobotEnv(headless=True, random_spawn=False)
        positions = {(round(env.reset().x, 1), round(env.reset().y, 1)) for _ in range(5)}
        assert len(positions) == 1
        env.close()
