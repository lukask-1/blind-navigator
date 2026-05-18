[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Blind Navigator

Top-down 2D robot simulator with rigid-body physics, virtual sensors, and a PPO reinforcement-learning agent.

<div align="center">
  <img src="assets/demo_ppo.png" alt="Beschreibung" width="500"/>
</div>

## What is this?

Blind Navigator is a 2D simulator written in Python where a robot must navigate an obstacle-filled world and collect coins — without crashing into walls or boxes. The robot has no camera and no direct map of its surroundings. It perceives the world exclusively through two virtual sensors — a laser (single forward ray) and LiDAR (72 rays in a full circle) — plus the direction and distance to the three nearest coins.

**Physics:** The simulation is built on [pymunk](http://www.pymunk.org/), a Python wrapper around the Chipmunk 2D physics engine. Walls, obstacles, and the robot body are real rigid bodies with collision detection and friction. The drive model simulates differential steering: `forward` and `turn` in the range `[-1, 1]`.

**Sensors:** Both sensors work via raycasting against the physics space — no approximations or heuristics. Whatever the sensor cannot see (e.g. behind a box) is simply unknown to the robot.

**Coins:** 5 coins are placed randomly in the world at the start of each episode. Driving over a coin collects it. Once all coins are collected, a new set appears immediately and the episode continues.

**Reinforcement Learning:** A PPO agent (Proximal Policy Optimization via [stable-baselines3](https://stable-baselines3.readthedocs.io/)) learns to navigate and collect coins through pure trial and error. There are no hand-coded rules — the agent develops its behaviour entirely through interaction with the simulation, distributed across 10 parallel headless environments. The repo includes a pre-trained model (`model/ppo_best/best_model.zip`) and the corresponding TensorBoard logs — the agent can be run immediately after cloning, and the full training history is visible in TensorBoard right away.

**Editor:** Obstacles can be placed, scaled, and rotated via drag-and-drop at **http://localhost:8000/editor**, and the robot's spawn point can be set. The configuration is saved to `data/obstacles.json` and `data/spawn.json` and applied to the running simulation instantly.

**Web interface:** The simulator has no display dependencies and runs fully headless, making it easy to containerise with Docker. For visualisation, a FastAPI server streams the simulation state 60 times per second via WebSocket to an HTML canvas in the browser. Keyboard input travels back the same way.

---

## Docker

All modes run from the same image. Model files are stored on the host via volumes and persist across container restarts. Since the services serve different purposes, start them individually.

### Build the image

```bash
docker compose build
```

### Manual control

```bash
docker compose up drive
```

Open in browser: **http://localhost:8000**

### Run the PPO agent

```bash
docker compose up drive-ppo
```

Open in browser: **http://localhost:8000**

### PPO training

```bash
docker compose up train-ppo
```

Writes checkpoints every 50,000 steps to `./model/ppo_checkpoints/` and the best model (by eval reward) to `./model/ppo_best/`. TensorBoard logs are written to `./model/tensorboard_logs/`.

Resume training from a checkpoint:

```bash
# from the best saved model
docker compose run --rm train-ppo python -m model.train_rl --resume

# from a specific checkpoint
docker compose run --rm train-ppo python -m model.train_rl --resume model/ppo_checkpoints/rl_model_500000_steps
```

### Follow training progress live

```bash
docker compose up tensorboard
```

Open in browser: **http://localhost:6006**

---

## Running Locally

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Manual control

```bash
python main.py
```

Open in browser: **http://localhost:8000**

| Key | Action |
|-----|--------|
| W / ↑ | Forward |
| S / ↓ | Backward |
| A / ← | Turn left |
| D / → | Turn right |
| R | Reset simulation |
| E | Open editor |

### Train the PPO agent

```bash
python -m model.train_rl
```

Trains for 10 million steps across 10 parallel headless environments.

```bash
# resume from the best saved model
python -m model.train_rl --resume

# resume from a specific checkpoint
python -m model.train_rl --resume model/ppo_checkpoints/rl_model_500000_steps
```

### Run the PPO agent

The repo includes a pre-trained model — no training required.

```bash
python main.py --agent ppo
```

Open in browser: **http://localhost:8000**

```bash
# optional: specify a checkpoint path
python main.py --agent ppo --checkpoint model/ppo_best/best_model
```

---

## TensorBoard

TensorBoard visualises reward history, entropy, learning rate, and other training metrics.

```bash
tensorboard --logdir model/tensorboard_logs
```

Open in browser: **http://localhost:6006**

The repo includes the complete training logs for the bundled model (`model/tensorboard_logs/best_model/`). The full training run of 10 million steps is visible immediately after cloning — no training required. When running your own training session, the charts update live.

---

## Project Structure

```
robot_sim/
├── main.py              # entry point — starts FastAPI + uvicorn
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── data/
│   ├── obstacles.json   # obstacle config (editor output, overrides default)
│   └── spawn.json       # robot spawn position (editor output)
├── static/
│   ├── index.html       # browser frontend (canvas renderer + WebSocket client)
│   └── editor.html      # visual world editor
├── model/
│   ├── train_rl.py                    # PPO training via stable-baselines3
│   ├── ppo_best/best_model.zip        # pre-trained model (included in repo)
│   ├── ppo_checkpoints/               # periodic checkpoints (not in repo)
│   └── tensorboard_logs/best_model/   # training logs for bundled model (included in repo)
├── sim/
│   ├── env.py           # RobotEnv — step() / reset() / get_render_state()
│   ├── server.py        # FastAPI app, WebSocket loop, REST API, agent dispatch
│   ├── gym_env.py       # Gymnasium wrapper for stable-baselines3
│   ├── world.py         # physics space, walls, box obstacles
│   ├── robot.py         # robot body, differential drive, tyre friction
│   └── sensors.py       # LaserSensor, LidarSensor
└── tests/
    ├── test_env.py
    ├── test_gym_env.py
    ├── test_robot.py
    ├── test_sensors.py
    └── test_world.py
```

---

## Editor

The visual editor is available at **http://localhost:8000/editor** (in both manual and PPO mode). Press **E** inside the simulator to open it.

<div align="center">
  <img src="assets/demo_editor.png" alt="Beschreibung" width="500"/>
</div>

In the editor you can:
- **Add obstacles** by clicking, move them by dragging, resize and rotate them via handles, and delete them by double-clicking
- **Set the robot's spawn point** by clicking on the map

Changes are applied to the running simulation immediately via the REST API (`POST /api/obstacles`, `POST /api/spawn`). The configuration is persisted to `data/obstacles.json` and `data/spawn.json` and loaded automatically on the next start.

---

## Sensors

**Laser** — single forward ray, range 250 px, blind zone < 4 px. Returns distance in pixels, `None` outside range. Rendered in the browser as a yellow ray.

**LiDAR** — 72 rays at 5° resolution, 360°, range 150 px. Returns a distance per ray, `None` on no hit. Rendered in the browser as cyan rays with hit points.

---

## Reinforcement Learning (PPO)

The PPO agent learns exclusively through interaction with the simulation — no hand-coded rules.

**Gymnasium interface (`sim/gym_env.py`):**
- `observation_space`: Box(−1, 1, shape=(85,)) — 72 LiDAR distances + laser + vx + vy + angular velocity + 9 coin features (exists/bearing/distance for the 3 nearest coins)
- `action_space`: Box(−1, 1, shape=(2,)) — `[forward, turn]`

**Reward function:**

| Term | Value | Description |
|------|-------|-------------|
| Forward motion | `+0.2 * clip(fwd / VEL_MAX, −1, 1)` | rewards driving in the forward direction |
| Spinning penalty | `−0.3 * (EMA_ω / ANG_VEL_MAX)²` | penalises spinning in place (EMA α=0.1) |
| Proximity penalty | `−0.5 * danger * fwd` | penalises racing toward obstacles |
| Approach reward | `+10 * Δdist / diagonal` | potential-based: reward for closing distance to nearest coin |
| Collect coin | `+40` | per coin |
| All-coins bonus | `+50` | once, when all coins are collected |
| Step penalty | `−0.01` | time pressure against idling |
| Truncation penalty | `−8 * n_remaining` | at episode end, per uncollected coin |
| Collision | `−10` | episode ends immediately |

**Training:**
- 10,000,000 steps, 10 parallel headless environments (`n_envs=10`)
- Network: MLP `[256, 128]`
- Hyperparameters: `lr=3e-4`, `n_steps=4096`, `batch_size=256`, `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`, `ent_coef=0.01`
- Evaluation every 200,000 steps over 3 episodes → best model is saved
- Checkpoints every 50,000 steps
- TensorBoard logging to `model/tensorboard_logs/`
