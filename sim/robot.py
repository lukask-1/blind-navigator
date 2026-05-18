import math
import pymunk


ROBOT_W = 40   # length (forward axis)
ROBOT_H = 26   # width  (lateral axis)
DRIVE_FORCE      = 500
BRAKE_MULTIPLIER = 3.0   # brakes stronger than drive motors; stops from VEL_MAX in ~75 px
TURN_TORQUE      = 15000
MAX_ANGULAR_VELOCITY  = 3.5    # rad/s
MAX_LINEAR_VELOCITY   = 300.0  # px/s  — matches VEL_MAX in gym_env
MASS = 2.5

def _rotate(points: list[tuple[float, float]], angle: float, cx: float, cy: float):
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return [
        [cx + cos_a * x - sin_a * y, cy + sin_a * x + cos_a * y]
        for x, y in points
    ]


class Robot:
    def __init__(self, space: pymunk.Space, x: float, y: float):
        moment = pymunk.moment_for_box(MASS, (ROBOT_W, ROBOT_H))
        self.body = pymunk.Body(MASS, moment)
        self.body.position = (x, y)

        self.shape = pymunk.Poly.create_box(self.body, (ROBOT_W, ROBOT_H))
        self.shape.elasticity = 0.2
        self.shape.friction = 0.9
        space.add(self.body, self.shape)

    def apply_drive(self, forward: float, turn: float):
        fwd_speed = self.body.velocity.dot(
            pymunk.Vec2d(math.cos(self.body.angle), math.sin(self.body.angle))
        )
        is_braking = forward < 0 and fwd_speed > 0
        if not (forward > 0 and fwd_speed >= MAX_LINEAR_VELOCITY):
            force = forward * DRIVE_FORCE * (BRAKE_MULTIPLIER if is_braking else 1.0)
            self.body.apply_force_at_local_point((force, 0), (0, 0))
        av = self.body.angular_velocity
        if not (turn > 0 and av >= MAX_ANGULAR_VELOCITY) and not (turn < 0 and av <= -MAX_ANGULAR_VELOCITY):
            self.body.torque += turn * TURN_TORQUE
        self._apply_tire_friction(turning=turn != 0)

    def _apply_tire_friction(self, turning: bool):
        angle = self.body.angle
        forward_dir = pymunk.Vec2d(math.cos(angle), math.sin(angle))
        lateral_dir = pymunk.Vec2d(-math.sin(angle), math.cos(angle))

        vel = self.body.velocity
        forward_speed = vel.dot(forward_dir)
        lateral_speed = vel.dot(lateral_dir)

        self.body.velocity = forward_dir * forward_speed + lateral_dir * lateral_speed * 0.08

        if not turning:
            self.body.angular_velocity *= 0.80
