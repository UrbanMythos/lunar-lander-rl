"""Your reward rules. This is the file to experiment with."""
import gymnasium as gym
import numpy as np

MODES = ["none", "time", "hover", "fixed"]


def upright_and_slow(obs):
    speed = np.hypot(obs[2], obs[3])
    return bool(abs(obs[4]) < 0.1 and speed < 0.2)


class MyReward(gym.Wrapper):
    def __init__(self, env, mode="none"):
        super().__init__(env)
        self.mode = mode
        self.was_good = False

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.was_good = upright_and_slow(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        good = upright_and_slow(obs)

        if self.mode == "time":      # small fee for taking too long
            reward -= 0.05
        elif self.mode == "hover":   # deliberately broken: pays for sitting still
            reward += 1.0 if good else 0.0
        elif self.mode == "fixed":   # pays only for the change, plus the fee
            reward += float(good) - float(self.was_good)
            reward -= 0.05

        self.was_good = good
        return obs, reward, terminated, truncated, info
