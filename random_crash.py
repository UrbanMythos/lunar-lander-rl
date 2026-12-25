"""Step 2: watch a random rocket crash."""
import gymnasium as gym

env = gym.make("LunarLander-v3", render_mode="human")
obs, info = env.reset()
score, attempts = 0.0, 0

while attempts < 3:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    score += reward
    if terminated or truncated:
        attempts += 1
        print(f"attempt {attempts}: score {score:.0f}")
        print("last observation:", obs.round(2))
        obs, info = env.reset()
        score = 0.0

env.close()
