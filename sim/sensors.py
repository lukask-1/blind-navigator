import math
import pymunk
from typing import Optional

TAU = 2 * math.pi
_SENSOR_GROUP = 1  # pymunk filter group used to exclude ignore_shape from raycasts


class LaserSensor:
    """
    Single-beam laser sensor mounted at a fixed local position on a body.

    min_range: blind zone — distances closer than this return None
    max_range: beam length in pixels
    """

    def __init__(
        self,
        body: pymunk.Body,
        ignore_shape: pymunk.Shape = None,
        *,
        mount_local: tuple[float, float] = (0.0, 0.0),
        min_range: float = 15.0,
        max_range: float = 300.0,
    ):
        self.body = body
        self.ignore_shape = ignore_shape
        self.mount_local = pymunk.Vec2d(*mount_local)
        self.min_range = min_range
        self.max_range = max_range

        self._distance: Optional[float] = None
        self._hit_point: Optional[pymunk.Vec2d] = None

        if ignore_shape is not None:
            ignore_shape.filter = pymunk.ShapeFilter(group=_SENSOR_GROUP)
            self._filter = pymunk.ShapeFilter(group=_SENSOR_GROUP)
        else:
            self._filter = pymunk.ShapeFilter()

    def sense(self, space: pymunk.Space) -> Optional[float]:
        angle = self.body.angle
        origin = self.body.local_to_world(self.mount_local)
        direction = pymunk.Vec2d(math.cos(angle), math.sin(angle))
        beam_end = origin + direction * self.max_range

        hit = space.segment_query_first(origin, beam_end, 1, self._filter)

        if hit is None:
            self._distance = None
            self._hit_point = None
            return None

        dist = (hit.point - origin).length

        if dist < self.min_range:
            self._distance = None
            self._hit_point = None
            return None

        self._distance = dist
        self._hit_point = hit.point
        return dist

    @property
    def distance(self) -> Optional[float]:
        return self._distance


class LidarSensor:
    """
    360-degree LiDAR mounted at a fixed local position on a body.

    Casts `num_rays` evenly-spaced beams every frame.
    readings: list of (angle_world, distance) — None distance means no hit.
    """

    def __init__(
        self,
        body: pymunk.Body,
        ignore_shape: pymunk.Shape = None,
        *,
        mount_local: tuple[float, float] = (0.0, 0.0),
        num_rays: int = 72,
        max_range: float = 250.0,
        min_range: float = 5.0,
    ):
        self.body = body
        self.ignore_shape = ignore_shape
        self.mount_local = pymunk.Vec2d(*mount_local)
        self.num_rays = num_rays
        self.max_range = max_range
        self.min_range = min_range

        self.readings: list[tuple[float, Optional[float]]] = []

        if ignore_shape is not None:
            ignore_shape.filter = pymunk.ShapeFilter(group=_SENSOR_GROUP)
            self._filter = pymunk.ShapeFilter(group=_SENSOR_GROUP)
        else:
            self._filter = pymunk.ShapeFilter()

    def sense(self, space: pymunk.Space) -> list[tuple[float, Optional[float]]]:
        origin = self.body.local_to_world(self.mount_local)
        self.readings.clear()

        angle_step = TAU / self.num_rays
        base_angle = self.body.angle

        for i in range(self.num_rays):
            ray_angle = base_angle + angle_step * i
            direction = pymunk.Vec2d(math.cos(ray_angle), math.sin(ray_angle))
            beam_end = origin + direction * self.max_range

            hit = space.segment_query_first(origin, beam_end, 1, self._filter)

            if hit is None:
                self.readings.append((ray_angle, None))
                continue

            dist = (hit.point - origin).length
            self.readings.append((ray_angle, dist if dist >= self.min_range else None))

        return self.readings
