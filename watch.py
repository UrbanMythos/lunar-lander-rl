"""Score a model with your wrapper OFF and record videos.
Example: python watch.py ppo_none_seed0"""
import sys

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

if len(sys.argv) != 2:
    sys.exit("usage: python watch.py MODEL_NAME")
name = sys.argv[1]
model = PPO.load(name, device="cpu")

env = gym.make("LunarLander-v3", render_mode="rgb_array")
env = RecordVideo(env, f"videos/{name}", episode_trigger=lambda i: i < 3,
                  name_prefix=name)

scores, lengths = [], []
for episode in range(20):
    obs, info = env.reset(seed=1000 + episode)
    score, frames, done = 0.0, 0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        score += reward
        frames += 1
        done = terminated or truncated
    scores.append(score)
    lengths.append(frames)
env.close()

print(f"average score: {np.mean(scores):.0f}  (solved is 200+)")
print(f"worst / best:  {min(scores):.0f} / {max(scores):.0f}")
print(f"average length: {np.mean(lengths):.0f} frames (1000 = timed out)")
