from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import random

import pymunk

from sim.world import World, WALL_THICKNESS

_OBSTACLES_FILE = Path(__file__).parent.parent / "data" / "obstacles.json"
_SPAWN_FILE     = Path(__file__).parent.parent / "data" / "spawn.json"
_DEFAULT_SPAWN  = (300.0, 350.0)

_DEFAULT_OBSTACLES = [
    {"cx": 205.5, "cy": 191.0, "w": 104.0, "h": 182.0, "angle":  0.88,    "color": [135,  78, 254]},
    {"cx": 619.5, "cy": 486.5, "w": 156.0, "h": 155.0, "angle":  0.8735,  "color": [  0, 109, 143]},
    {"cx": 427.5, "cy": 342.0, "w":  94.0, "h":  98.0, "angle":  0.0,     "color": [178,  34,  34]},
    {"cx": 232.5, "cy": 535.0, "w": 138.0, "h": 138.0, "angle":  0.0,     "color": [255, 252,  65]},
    {"cx": 661.0, "cy": 172.5, "w":  95.0, "h": 167.0, "angle": -1.8904,  "color": [204, 232, 181]},
]


def _normalize_obstacle(obs: dict) -> dict:
    """Accept both legacy {x,y,w,h} and new {cx,cy,w,h,angle} format."""
    if "cx" in obs:
        return obs
    w, h = obs["w"], obs["h"]
    return {
        "cx": obs["x"] + w / 2,
        "cy": obs["y"] + h / 2,
        "w": w, "h": h,
        "angle": obs.get("angle", 0.0),
        "color": obs["color"],
    }


def _load_obstacles() -> list[dict]:
    raw = json.loads(_OBSTACLES_FILE.read_text()) if _OBSTACLES_FILE.exists() else _DEFAULT_OBSTACLES
    return [_normalize_obstacle(o) for o in raw]


def _save_obstacles(data: list[dict]) -> None:
    _OBSTACLES_FILE.write_text(json.dumps(data, indent=2))


def _load_spawn() -> tuple[float, float]:
    if _SPAWN_FILE.exists():
        d = json.loads(_SPAWN_FILE.read_text())
        return (float(d["x"]), float(d["y"]))
    return _DEFAULT_SPAWN


def _save_spawn(x: float, y: float) -> None:
    _SPAWN_FILE.write_text(json.dumps({"x": round(x, 1), "y": round(y, 1)}, indent=2))


from sim.robot import Robot, ROBOT_W, ROBOT_H, _rotate
from sim.sensors import LaserSensor, LidarSensor

COIN_RADIUS  = 28.0   # px — robot half-diagonal ≈ 24 px, so 28 px covers genuine overlap
NUM_COINS    = 5      # coins spawned per episode


@dataclass
class Action:
    forward: float = 0.0   # [-1, 1]
    turn: float    = 0.0   # [-1, 1]  positive = clockwise


@dataclass
class Observation:
    x:                float
    y:                float
    angle:            float
    vx:               float
    vy:               float
    angular_velocity: float
    laser_distance:   Optional[float]
    lidar:            list[tuple[float, Optional[float]]] = field(default_factory=list)
    coins:            list[dict] = field(default_factory=list)  # {x, y, collected}


class RobotEnv:
    """
    Self-contained simulation environment (headless, no display dependencies).

    Usage::

        env = RobotEnv()
        obs = env.reset()
        while True:
            action = my_agent.act(obs)
            obs = env.step(action)
            state = env.get_render_state()   # send to browser via WebSocket
    """

    FPS = 60

    def __init__(
        self,
        width: int = 900,
        height: int = 700,
        *,
        headless: bool = False,   # kept for backward compat with gym_env
        spawn: tuple[float, float] | None = None,
        random_spawn: bool = False,
    ):
        self.width = width
        self.height = height
        self.headless = headless
        self._spawn = spawn or _load_spawn()
        self._random_spawn = random_spawn

        self._world = World(width, height)
        self._setup_obstacles()
        self._robot = Robot(self._world.space, *self._spawn)

        self._laser = LaserSensor(
            self._robot.body,
            self._robot.shape,
            mount_local=(ROBOT_W / 2, 0),
            min_range=4.0,
            max_range=250.0,
        )
        self._lidar = LidarSensor(
            self._robot.body,
            self._robot.shape,
            mount_local=(0, 0),
            num_rays=72,
            min_range=10.0,
            max_range=150.0,
        )

        self.collided = False
        self._robot.shape.collision_type = 1
        self._world.space.on_collision(1, 0, begin=self._on_collision)

        self._coins: list[dict] = []
        self.coins_collected = 0
        self.resample_coins()

    def _on_collision(self, *_) -> None:
        self.collided = True

    # ------------------------------------------------------------------
    def resample_coins(self) -> None:
        positions = self._sample_coin_positions(NUM_COINS)
        self._coins = [{"x": x, "y": y, "collected": False} for x, y in positions]
        self.coins_collected = 0

    def _sample_coin_positions(self, n: int) -> list[tuple[float, float]]:
        margin = WALL_THICKNESS + 30
        placed: list[tuple[float, float]] = []
        for _ in range(n):
            for _ in range(200):
                x = random.uniform(margin, self.width  - margin)
                y = random.uniform(margin, self.height - margin)
                # reject if inside/near any obstacle or wall (static shapes only)
                hits = self._world.space.point_query(
                    (x, y), COIN_RADIUS + 10, pymunk.ShapeFilter()
                )
                if any(h.shape.body.body_type == pymunk.Body.STATIC for h in hits):
                    continue
                # reject if too close to an already-placed coin
                if any(math.hypot(x - px, y - py) < COIN_RADIUS * 3 for px, py in placed):
                    continue
                placed.append((x, y))
                break
            else:
                placed.append((
                    random.uniform(margin, self.width  - margin),
                    random.uniform(margin, self.height - margin),
                ))
        return placed

    def _setup_obstacles(self):
        self._apply_obstacles(_load_obstacles())

    def reload_obstacles(self, data: list[dict]) -> None:
        normalized = [_normalize_obstacle(o) for o in data]
        _save_obstacles(normalized)
        self._apply_obstacles(normalized)

    def reload_obstacles_from_file(self) -> None:
        self._apply_obstacles(_load_obstacles())

    def _apply_obstacles(self, obstacles: list[dict]) -> None:
        self._world.remove_all_obstacles()
        for obs in obstacles:
            w, h = obs["w"], obs["h"]
            self._world.add_box(
                obs["cx"] - w / 2, obs["cy"] - h / 2,
                w, h, tuple(obs["color"]), obs.get("angle", 0.0),
            )

    def reload_spawn(self, x: float, y: float) -> None:
        _save_spawn(x, y)
        self._spawn = (x, y)
        self.reset()

    def get_spawn_data(self) -> dict:
        return {"x": self._spawn[0], "y": self._spawn[1]}

    def get_obstacles_data(self) -> list[dict]:
        result = []
        for body, shape, color in self._world.obstacles:
            local_verts = shape.get_vertices()
            xs = [v.x for v in local_verts]
            ys = [v.y for v in local_verts]
            result.append({
                "cx": round(body.position.x, 2),
                "cy": round(body.position.y, 2),
                "w": round(max(xs) - min(xs)),
                "h": round(max(ys) - min(ys)),
                "angle": round(body.angle, 4),
                "color": list(color),
            })
        return result

    # ------------------------------------------------------------------
    def _sample_spawn(self) -> tuple[float, float, float]:
        """Return a random (x, y, angle) that doesn't overlap any obstacle."""
        margin = WALL_THICKNESS + max(ROBOT_W, ROBOT_H)
        temp_body = pymunk.Body(body_type=pymunk.Body.STATIC)
        temp_shape = pymunk.Poly.create_box(temp_body, (ROBOT_W, ROBOT_H))

        for _ in range(100):
            x = random.uniform(margin, self.width - margin)
            y = random.uniform(margin, self.height - margin)
            angle = random.uniform(0, 2 * math.pi)
            temp_body.position = (x, y)
            temp_body.angle = angle
            if not self._world.space.shape_query(temp_shape):
                return x, y, angle

        # fallback to fixed spawn if no free position found
        return self._spawn[0], self._spawn[1], 0.0

    def reset(self) -> Observation:
        b = self._robot.body
        if self._random_spawn:
            x, y, angle = self._sample_spawn()
            b.position = pymunk.Vec2d(x, y)
            b.angle = angle
        else:
            b.position = pymunk.Vec2d(*self._spawn)
            b.angle = 0.0
        b.velocity = pymunk.Vec2d(0, 0)
        b.angular_velocity = 0.0
        self.resample_coins()
        self._laser.sense(self._world.space)
        self._lidar.sense(self._world.space)
        return self._get_obs()

    # ------------------------------------------------------------------
    def step(self, action: Action) -> Observation:
        self.collided = False
        self.coins_collected_this_step = 0
        dt = 1.0 / self.FPS
        self._robot.apply_drive(
            max(-1.0, min(1.0, action.forward)),
            max(-1.0, min(1.0, action.turn)),
        )
        self._world.step(dt)
        self._laser.sense(self._world.space)
        self._lidar.sense(self._world.space)
        self._check_coin_collection()
        return self._get_obs()

    def _check_coin_collection(self) -> None:
        rx, ry = self._robot.body.position
        for coin in self._coins:
            if not coin["collected"] and math.hypot(rx - coin["x"], ry - coin["y"]) < COIN_RADIUS:
                coin["collected"] = True
                self.coins_collected += 1
                self.coins_collected_this_step += 1

    # ------------------------------------------------------------------
    def get_render_state(self, overlay: str = "") -> dict:
        """Serialize the current frame as a JSON-friendly dict for the browser."""
        obs = self._get_obs()
        cx, cy = self._robot.body.position
        angle = self._robot.body.angle
        hw, hh = ROBOT_W / 2, ROBOT_H / 2

        body_pts = _rotate([(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)], angle, cx, cy)
        nose_pts = _rotate([(hw * 0.5, -hh), (hw, 0), (hw * 0.5, hh)], angle, cx, cy)

        obstacles = []
        for body, shape, color in self._world.obstacles:
            verts = [[v.x, v.y] for v in (body.local_to_world(v) for v in shape.get_vertices())]
            obstacles.append({"verts": verts, "color": list(color)})

        lidar_origin = self._lidar.body.local_to_world(self._lidar.mount_local)
        ox, oy = lidar_origin.x, lidar_origin.y
        rays = []
        for ray_angle, dist in self._lidar.readings:
            dx = math.cos(ray_angle)
            dy = math.sin(ray_angle)
            if dist is not None:
                rays.append({"ox": ox, "oy": oy,
                             "hx": ox + dx * dist, "hy": oy + dy * dist,
                             "hit": True})
            else:
                rays.append({"ox": ox, "oy": oy,
                             "hx": ox + dx * self._lidar.max_range,
                             "hy": oy + dy * self._lidar.max_range,
                             "hit": False})

        laser_origin = self._laser.body.local_to_world(self._laser.mount_local)
        laser_angle = self._laser.body.angle
        laser_hit = None
        if self._laser._hit_point is not None:
            laser_hit = [self._laser._hit_point.x, self._laser._hit_point.y]

        speed = (obs.vx ** 2 + obs.vy ** 2) ** 0.5

        coins_data = [
            {"x": c["x"], "y": c["y"], "collected": c["collected"]}
            for c in self._coins
        ]

        return {
            "world": {
                "width": self.width,
                "height": self.height,
                "wall_thickness": WALL_THICKNESS,
                "obstacles": obstacles,
                "coins": coins_data,
            },
            "robot": {
                "body_pts": body_pts,
                "nose_pts": nose_pts,
            },
            "lidar": {
                "ox": ox,
                "oy": oy,
                "rays": rays,
            },
            "laser": {
                "ox": laser_origin.x,
                "oy": laser_origin.y,
                "far_x": laser_origin.x + math.cos(laser_angle) * self._laser.max_range,
                "far_y": laser_origin.y + math.sin(laser_angle) * self._laser.max_range,
                "hit": laser_hit,
            },
            "hud": {
                "speed": round(speed, 1),
                "angular_velocity": round(obs.angular_velocity, 3),
                "laser_distance": round(obs.laser_distance, 1) if obs.laser_distance is not None else None,
                "coins_collected": self.coins_collected,
                "coins_total": len(self._coins),
                "overlay": overlay,
            },
        }

    # ------------------------------------------------------------------
    def render(self, overlay: str = "") -> None:
        """No-op — kept for backward compatibility with gym_env."""

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------
    def _get_obs(self) -> Observation:
        b = self._robot.body
        return Observation(
            x=b.position.x,
            y=b.position.y,
            angle=b.angle,
            vx=b.velocity.x,
            vy=b.velocity.y,
            angular_velocity=b.angular_velocity,
            laser_distance=self._laser.distance,
            lidar=list(self._lidar.readings),
            coins=[dict(c) for c in self._coins],
        )
