import math
import pymunk
import pytest

from sim.sensors import LaserSensor, LidarSensor


def _make_body_and_ignore_shape(x=0.0, y=0.0, angle=0.0):
    """Static body + shape used as the sensor's ignore_shape (not added to space)."""
    body = pymunk.Body(body_type=pymunk.Body.STATIC)
    body.position = (x, y)
    body.angle = angle
    shape = pymunk.Poly.create_box(body, (1, 1))
    return body, shape


def _add_vertical_wall(space, x, y_from=-50, y_to=50, thickness=1):
    """Adds a vertical wall segment at the given x coordinate."""
    seg = pymunk.Segment(space.static_body, (x, y_from), (x, y_to), thickness)
    space.add(seg)
    return seg


class TestLaserSensor:
    def test_empty_space_returns_none(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape()
        sensor = LaserSensor(body, ignore, mount_local=(0, 0), min_range=5.0, max_range=200.0)
        assert sensor.sense(space) is None

    def test_detects_obstacle_at_known_distance(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        # Vertical wall at x=100, robot facing right (angle=0)
        _add_vertical_wall(space, x=100)
        sensor = LaserSensor(body, ignore, mount_local=(0, 0), min_range=5.0, max_range=200.0)
        dist = sensor.sense(space)
        assert dist is not None
        assert abs(dist - 100.0) < 3.0

    def test_obstacle_beyond_max_range_returns_none(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        _add_vertical_wall(space, x=250)
        sensor = LaserSensor(body, ignore, mount_local=(0, 0), min_range=5.0, max_range=200.0)
        assert sensor.sense(space) is None

    def test_obstacle_in_blind_zone_returns_none(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        _add_vertical_wall(space, x=3)  # closer than min_range=10
        sensor = LaserSensor(body, ignore, mount_local=(0, 0), min_range=10.0, max_range=200.0)
        assert sensor.sense(space) is None

    def test_distance_property_updated_after_sense(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        _add_vertical_wall(space, x=80)
        sensor = LaserSensor(body, ignore, mount_local=(0, 0), min_range=5.0, max_range=200.0)
        sensor.sense(space)
        assert sensor.distance is not None
        assert abs(sensor.distance - 80.0) < 3.0

    def test_distance_property_none_when_no_hit(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape()
        sensor = LaserSensor(body, ignore, mount_local=(0, 0))
        sensor.sense(space)
        assert sensor.distance is None

    def test_mount_offset_shifts_ray_origin(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        # Wall at x=150; sensor mounted at x_offset=50 → distance ≈ 100
        _add_vertical_wall(space, x=150)
        sensor = LaserSensor(body, ignore, mount_local=(50, 0), min_range=5.0, max_range=200.0)
        dist = sensor.sense(space)
        assert dist is not None
        assert abs(dist - 100.0) < 3.0

    def test_ignore_shape_excluded(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        # Add the ignore shape to the space at x=50 (in range)
        space.add(body, ignore)
        # No other wall — if ignore_shape were NOT excluded the sensor would hit it
        sensor = LaserSensor(body, ignore, mount_local=(0, 0), min_range=1.0, max_range=200.0)
        dist = sensor.sense(space)
        # The ignore shape is a 1×1 box at (0,0); it's excluded, so no hit
        assert dist is None


class TestLidarSensor:
    def test_correct_number_of_rays(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape()
        sensor = LidarSensor(body, ignore, num_rays=36)
        readings = sensor.sense(space)
        assert len(readings) == 36

    def test_default_72_rays(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape()
        sensor = LidarSensor(body, ignore)
        readings = sensor.sense(space)
        assert len(readings) == 72

    def test_empty_space_all_none(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape()
        sensor = LidarSensor(body, ignore, num_rays=8)
        readings = sensor.sense(space)
        assert all(d is None for _, d in readings)

    def test_detects_obstacle_in_forward_ray(self):
        space = pymunk.Space()
        # angle=0 → ray 0 points right; wall at x=100
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        _add_vertical_wall(space, x=100)
        # num_rays=4: angles 0, π/2, π, 3π/2
        sensor = LidarSensor(body, ignore, num_rays=4, max_range=200.0, min_range=5.0)
        readings = sensor.sense(space)
        angle0, dist0 = readings[0]
        assert dist0 is not None
        assert abs(dist0 - 100.0) < 3.0

    def test_obstacle_beyond_max_range_returns_none(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        _add_vertical_wall(space, x=300)
        sensor = LidarSensor(body, ignore, num_rays=4, max_range=200.0, min_range=5.0)
        readings = sensor.sense(space)
        _, dist0 = readings[0]
        assert dist0 is None

    def test_obstacle_in_blind_zone_returns_none(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        _add_vertical_wall(space, x=3)
        sensor = LidarSensor(body, ignore, num_rays=4, max_range=200.0, min_range=10.0)
        readings = sensor.sense(space)
        _, dist0 = readings[0]
        assert dist0 is None

    def test_readings_cleared_between_calls(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape()
        sensor = LidarSensor(body, ignore, num_rays=8)
        sensor.sense(space)
        sensor.sense(space)
        assert len(sensor.readings) == 8  # not doubled

    def test_ray_angles_increase_monotonically(self):
        space = pymunk.Space()
        body, ignore = _make_body_and_ignore_shape(x=0, y=0, angle=0)
        sensor = LidarSensor(body, ignore, num_rays=8)
        readings = sensor.sense(space)
        angles = [a for a, _ in readings]
        assert all(angles[i] < angles[i + 1] for i in range(len(angles) - 1))
