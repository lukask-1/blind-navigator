import pymunk

WALL_THICKNESS = 20


class World:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.space = pymunk.Space()
        self.space.damping = 0.8
        self.obstacles: list[tuple[pymunk.Body, pymunk.Shape, tuple[int, int, int]]] = []
        self._add_boundary_walls()

    def _add_boundary_walls(self):
        t = WALL_THICKNESS
        w, h = self.width, self.height
        walls = [
            [(0, 0), (w, 0)],
            [(0, h), (w, h)],
            [(0, 0), (0, h)],
            [(w, 0), (w, h)],
        ]
        for a, b in walls:
            shape = pymunk.Segment(self.space.static_body, a, b, t / 2)
            shape.elasticity = 0.3
            shape.friction = 0.8
            self.space.add(shape)

    def add_box(self, x: float, y: float, w: float, h: float,
                color: tuple[int, int, int], angle: float = 0.0):
        body = pymunk.Body(body_type=pymunk.Body.STATIC)
        body.position = (x + w / 2, y + h / 2)
        body.angle = angle
        shape = pymunk.Poly.create_box(body, (w, h))
        shape.elasticity = 0.3
        shape.friction = 0.8
        self.space.add(body, shape)
        self.obstacles.append((body, shape, color))

    def remove_all_obstacles(self):
        for body, shape, color in self.obstacles:
            self.space.remove(body, shape)
        self.obstacles.clear()

    def step(self, dt: float):
        self.space.step(dt)
