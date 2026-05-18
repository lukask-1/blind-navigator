from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from sim.env import RobotEnv, Action

_STATIC = Path(__file__).parent.parent / "static"


class ObstacleItem(BaseModel):
    cx: float
    cy: float
    w: float
    h: float
    angle: float = 0.0
    color: list[int]


class SpawnPoint(BaseModel):
    x: float
    y: float


def create_app(agent: str = "keyboard", checkpoint: Optional[str] = None) -> FastAPI:
    app = FastAPI()

    _ppo_policy = None

    if agent == "ppo":
        from stable_baselines3 import PPO
        ckpt = checkpoint or "model/ppo_best/best_model"
        _ppo_policy = PPO.load(ckpt)
        print(f"PPO model loaded from {ckpt!r}")

    # Shared env — persists across WebSocket connections so live-reload works
    env = RobotEnv()

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse((_STATIC / "index.html").read_text())

    @app.get("/editor")
    async def editor() -> HTMLResponse:
        return HTMLResponse((_STATIC / "editor.html").read_text())

    @app.get("/api/obstacles")
    async def get_obstacles() -> JSONResponse:
        return JSONResponse(env.get_obstacles_data())

    @app.post("/api/obstacles")
    async def save_obstacles(obstacles: list[ObstacleItem]) -> JSONResponse:
        data = [o.model_dump() for o in obstacles]
        env.reload_obstacles(data)
        return JSONResponse({"ok": True, "count": len(data)})

    @app.get("/api/spawn")
    async def get_spawn() -> JSONResponse:
        return JSONResponse(env.get_spawn_data())

    @app.post("/api/spawn")
    async def save_spawn(spawn: SpawnPoint) -> JSONResponse:
        env.reload_spawn(spawn.x, spawn.y)
        return JSONResponse({"ok": True})

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()

        obs = env.reset()
        kb_action = Action()

        if _ppo_policy:
            overlay = "[ PPO AGENT ]  [R] reset  [E] editor"
        else:
            overlay = "[WASD] steer  [R] reset  [E] editor"

        async def recv_loop():
            nonlocal kb_action
            try:
                async for msg in ws.iter_json():
                    if msg.get("type") == "reset":
                        env.reset()
                    elif "forward" in msg or "turn" in msg:
                        kb_action = Action(
                            forward=float(msg.get("forward", 0.0)),
                            turn=float(msg.get("turn", 0.0)),
                        )
            except (WebSocketDisconnect, RuntimeError):
                pass

        recv_task = asyncio.create_task(recv_loop())

        try:
            while True:
                t0 = asyncio.get_event_loop().time()

                if _ppo_policy:
                    from sim.gym_env import obs_to_array
                    arr, _ = _ppo_policy.predict(obs_to_array(obs), deterministic=True)
                    action = Action(forward=float(arr[0]), turn=float(arr[1]))
                else:
                    action = kb_action

                obs = env.step(action)
                if all(c["collected"] for c in obs.coins):
                    env.resample_coins()
                await ws.send_json(env.get_render_state(overlay=overlay))

                elapsed = asyncio.get_event_loop().time() - t0
                await asyncio.sleep(max(0.0, 1 / RobotEnv.FPS - elapsed))

        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            recv_task.cancel()

    return app
