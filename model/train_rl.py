"""
PPO training via stable-baselines3.

    source .venv/bin/activate
    python -m model.train_rl                                    # fresh run
    python -m model.train_rl --resume                          # continue from model/ppo_best/best_model
    python -m model.train_rl --resume model/ppo_checkpoints/rl_model_500000_steps

Checkpoint with best eval reward → model/ppo_best/
Final model                      → model/ppo_policy.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.vec_env import SubprocVecEnv

from sim.gym_env import RobotGymEnv

# -----------------------------------------------------------------------
TOTAL_TIMESTEPS = 10_000_000
N_ENVS          = 10         # parallel headless envs (one per CPU core, leave one free)
EVAL_FREQ       = 200_000    # steps between headless evaluations (keep low relative to total)
N_EVAL_EPISODES = 3          # fewer episodes → less dead-time per eval
CHECKPOINT_FREQ = 50_000

BEST_DIR   = Path("model/ppo_best")
CKPT_DIR   = Path("model/ppo_checkpoints")
FINAL_PATH = Path("model/ppo_policy")
TB_LOG_DIR = Path("model/tensorboard_logs")
# -----------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", nargs="?", const=str(BEST_DIR / "best_model"),
                        metavar="CHECKPOINT",
                        help="Continue training from a checkpoint "
                             "(default: model/ppo_best/best_model)")
    args = parser.parse_args()

    train_env = make_vec_env(RobotGymEnv, n_envs=N_ENVS, vec_env_cls=SubprocVecEnv)
    eval_env  = make_vec_env(RobotGymEnv, n_envs=1, vec_env_cls=SubprocVecEnv)

    if args.resume:
        print(f"Resuming from {args.resume!r} …")
        model = PPO.load(args.resume, env=train_env, tensorboard_log=str(TB_LOG_DIR))
        reset_timesteps = False
    else:
        print("Starting fresh PPO run …")
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            tensorboard_log=str(TB_LOG_DIR),
            learning_rate=3e-4,
            n_steps=4096,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            policy_kwargs=dict(net_arch=[256, 128]),
        )
        reset_timesteps = True

    print(f"Training for {TOTAL_TIMESTEPS:,} more steps across {N_ENVS} envs …")

    callbacks = [
        EvalCallback(
            eval_env,
            best_model_save_path=str(BEST_DIR),
            eval_freq=max(EVAL_FREQ // N_ENVS, 1),
            n_eval_episodes=N_EVAL_EPISODES,
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=max(CHECKPOINT_FREQ // N_ENVS, 1),
            save_path=str(CKPT_DIR),
            verbose=0,
        ),
    ]

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=callbacks,
        reset_num_timesteps=reset_timesteps,
    )
    model.save(str(FINAL_PATH))
    print(f"\nFinal model → {FINAL_PATH}.zip")
    print(f"Best model  → {BEST_DIR}/best_model.zip")

if __name__ == "__main__":
    main()
