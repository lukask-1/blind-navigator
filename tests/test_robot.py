import math
import pymunk
import pytest

from sim.robot import _rotate, Robot, MAX_ANGULAR_VELOCITY, DRIVE_FORCE, TURN_TORQUE


class TestRotate:
    def test_zero_angle_is_identity(self):
        pts = [(1.0, 2.0), (-3.0, 4.0)]
        result = _rotate(pts, 0.0, 0.0, 0.0)
        for (rx, ry), (px, py) in zip(result, pts):
            assert abs(rx - px) < 1e-9
            assert abs(ry - py) < 1e-9

    def test_quarter_turn(self):
        # (1, 0) rotated 90° around origin → (0, 1)
        result = _rotate([(1.0, 0.0)], math.pi / 2, 0.0, 0.0)
        rx, ry = result[0]
        assert abs(rx - 0.0) < 1e-6
        assert abs(ry - 1.0) < 1e-6

    def test_half_turn(self):
        # (1, 0) rotated 180° → (-1, 0)
        result = _rotate([(1.0, 0.0)], math.pi, 0.0, 0.0)
        rx, ry = result[0]
        assert abs(rx - (-1.0)) < 1e-6
        assert abs(ry - 0.0) < 1e-6

    def test_rotation_with_translation_offset(self):
        # _rotate rotates around the ORIGIN, then translates by (cx, cy).
        # (1, 0) rotated 180° -> (-1, 0), then shifted by (5, 3) -> (4, 3)
        result = _rotate([(1.0, 0.0)], math.pi, 5.0, 3.0)
        rx, ry = result[0]
        assert abs(rx - 4.0) < 1e-6
        assert abs(ry - 3.0) < 1e-6

    def test_full_rotation_returns_to_start(self):
        pts = [(3.0, 4.0)]
        result = _rotate(pts, 2 * math.pi, 0.0, 0.0)
        rx, ry = result[0]
        assert abs(rx - 3.0) < 1e-6
        assert abs(ry - 4.0) < 1e-6

    def test_empty_list(self):
        assert _rotate([], 1.0, 0.0, 0.0) == []

    def test_multiple_points_all_rotated(self):
        pts = [(1.0, 0.0), (-1.0, 0.0)]
        result = _rotate(pts, math.pi, 0.0, 0.0)
        assert abs(result[0][0] - (-1.0)) < 1e-6
        assert abs(result[1][0] - 1.0) < 1e-6


class TestRobotApplyDrive:
    def setup_method(self):
        self.space = pymunk.Space()
        self.robot = Robot(self.space, 100.0, 100.0)

    def test_forward_drive_accelerates_robot(self):
        self.robot.apply_drive(1.0, 0.0)
        self.space.step(1.0 / 60)
        vx, _ = self.robot.body.velocity
        assert vx > 0

    def test_backward_drive_decelerates_robot(self):
        self.robot.apply_drive(-1.0, 0.0)
        self.space.step(1.0 / 60)
        vx, _ = self.robot.body.velocity
        assert vx < 0

    def test_clockwise_turn_increases_angular_velocity(self):
        self.robot.apply_drive(0.0, 1.0)
        self.space.step(1.0 / 60)
        assert self.robot.body.angular_velocity > 0

    def test_counterclockwise_turn(self):
        self.robot.apply_drive(0.0, -1.0)
        self.space.step(1.0 / 60)
        assert self.robot.body.angular_velocity < 0

    def test_angular_velocity_not_increased_past_positive_cap(self):
        self.robot.body.angular_velocity = MAX_ANGULAR_VELOCITY + 0.5
        initial_av = self.robot.body.angular_velocity
        self.robot.apply_drive(0.0, 1.0)  # clockwise — would exceed cap
        self.space.step(1.0 / 60)
        # tire friction may reduce av, but it must not increase past initial
        assert self.robot.body.angular_velocity <= initial_av + 0.01

    def test_angular_velocity_not_decreased_past_negative_cap(self):
        self.robot.body.angular_velocity = -(MAX_ANGULAR_VELOCITY + 0.5)
        initial_av = self.robot.body.angular_velocity
        self.robot.apply_drive(0.0, -1.0)  # counter-clockwise — would exceed cap
        self.space.step(1.0 / 60)
        assert self.robot.body.angular_velocity >= initial_av - 0.01

    def test_zero_action_does_not_add_torque(self):
        # With zero inputs the torque accumulator should stay at 0
        self.robot.apply_drive(0.0, 0.0)
        assert self.robot.body.torque == 0.0

    def test_tire_friction_damps_lateral_velocity(self):
        # Give the robot a purely lateral velocity and verify it damps quickly
        angle = self.robot.body.angle  # 0
        # lateral = perpendicular to forward
        self.robot.body.velocity = pymunk.Vec2d(-math.sin(angle), math.cos(angle)) * 100
        self.robot.apply_drive(0.0, 0.0)
        vx, vy = self.robot.body.velocity
        lateral_speed = abs(vy * math.cos(angle) - vx * math.sin(angle))
        assert lateral_speed < 10.0  # heavily damped (factor 0.08)
