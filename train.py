"""Train PPO.  Example: python train.py --reward hover --seed 1"""
import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from rewards import MODES, MyReward

parser = argparse.ArgumentParser()
parser.add_argument("--reward", choices=MODES, default="none")
parser.add_argument("--steps", type=int, default=1_000_000)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

# 16 copies of the game, so PPO gets varied experience in each update
env = make_vec_env(
    "LunarLander-v3", n_envs=16, seed=args.seed,
    wrapper_class=MyReward, wrapper_kwargs={"mode": args.reward},
)

# Settings close to the tuned ones in RL Baselines3 Zoo
model = PPO(
    "MlpPolicy", env, seed=args.seed, verbose=1, device="cpu",
    n_steps=1024, batch_size=64, n_epochs=4,
    gamma=0.999, gae_lambda=0.98, ent_coef=0.01,
)
model.learn(total_timesteps=args.steps)

name = f"ppo_{args.reward}_seed{args.seed}"
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)
model.save(str(model_dir / name))
print(f"saved {model_dir / (name + '.zip')}")
