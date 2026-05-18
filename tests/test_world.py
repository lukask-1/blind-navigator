import pymunk
import pytest

from sim.world import World, WALL_THICKNESS


@pytest.fixture
def world():
    return World(800, 600)


class TestWorldInit:
    def test_dimensions_stored(self, world):
        assert world.width == 800
        assert world.height == 600

    def test_space_created(self, world):
        assert isinstance(world.space, pymunk.Space)

    def test_damping_set(self, world):
        assert world.space.damping == pytest.approx(0.8)

    def test_boundary_walls_added(self, world):
        static_shapes = [s for s in world.space.shapes if isinstance(s, pymunk.Segment)]
        assert len(static_shapes) == 4

    def test_no_obstacles_initially(self, world):
        assert len(world.obstacles) == 0


class TestWorldAddBox:
    def test_obstacle_count_increases(self, world):
        world.add_box(100, 100, 50, 50, (255, 0, 0))
        assert len(world.obstacles) == 1

    def test_multiple_boxes(self, world):
        world.add_box(100, 100, 50, 50, (255, 0, 0))
        world.add_box(200, 200, 60, 40, (0, 0, 255))
        assert len(world.obstacles) == 2

    def test_box_is_static(self, world):
        world.add_box(100, 100, 50, 50, (0, 255, 0))
        body, shape, _ = world.obstacles[0]
        assert body.body_type == pymunk.Body.STATIC

    def test_box_position_centered(self, world):
        world.add_box(100, 100, 50, 50, (0, 255, 0))
        body, _, _ = world.obstacles[0]
        assert abs(body.position.x - 125.0) < 1e-6  # 100 + 50/2
        assert abs(body.position.y - 125.0) < 1e-6  # 100 + 50/2

    def test_box_color_stored(self, world):
        color = (178, 34, 34)  # firebrick
        world.add_box(0, 0, 10, 10, color)
        _, _, stored_color = world.obstacles[0]
        assert stored_color == color

    def test_box_shape_in_space(self, world):
        world.add_box(100, 100, 50, 50, (255, 0, 0))
        _, shape, _ = world.obstacles[0]
        assert shape in world.space.shapes


class TestWorldStep:
    def test_step_does_not_raise(self, world):
        world.step(1.0 / 60)

    def test_step_advances_dynamic_body(self, world):
        body = pymunk.Body(1.0, pymunk.moment_for_box(1.0, (10, 10)))
        body.position = (400, 300)
        body.velocity = (100, 0)
        shape = pymunk.Poly.create_box(body, (10, 10))
        world.space.add(body, shape)

        world.step(1.0 / 60)

        assert body.position.x > 400
