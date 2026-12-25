"""Create a four-model LunarLander showcase from successful evaluation episodes.

Run from the repository root:
    python create_showcase.py --max-attempts 30

For each model, tries deterministic episodes with consecutive seeds and keeps the
first episode whose ORIGINAL environment return reaches the 200-point benchmark.
Videos are saved under videos/showcase/. No training is performed.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "videos" / "showcase"
MODELS = {
    "baseline_none": "ppo_none_seed0.zip",
    "time_penalty": "ppo_time_seed0.zip",
    "hover_bonus": "ppo_hover_seed0.zip",
    "fixed_state": "ppo_fixed_seed0.zip",
}
THRESHOLD = 200.0


def run_episode(model: PPO, seed: int, video_dir: Path, prefix: str) -> tuple[float, int]:
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(video_dir),
        episode_trigger=lambda episode: episode == 0,
        name_prefix=prefix,
        disable_logger=True,
    )
    try:
        obs, _ = env.reset(seed=seed)
        total_reward = 0.0
        steps = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
            total_reward += float(reward)
            steps += 1
    finally:
        env.close()
    return total_reward, steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1000, help="First candidate environment seed")
    parser.add_argument("--max-attempts", type=int, default=30, help="Seeds to try per model")
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for label, filename in MODELS.items():
        path = MODEL_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing trained model: {path}")
        print(f"\nLoading {label}: {filename}")
        model = PPO.load(str(path), device="cpu")
        accepted = False
        for attempt in range(args.max_attempts):
            seed = args.seed + attempt
            # Isolate each attempt so unsuccessful clips can be discarded cleanly.
            attempt_dir = OUT_DIR / f"_{label}_attempt"
            if attempt_dir.exists():
                shutil.rmtree(attempt_dir)
            attempt_dir.mkdir(parents=True)
            score, steps = run_episode(model, seed, attempt_dir, label)
            clips = list(attempt_dir.glob("*.mp4"))
            if score >= THRESHOLD and clips:
                final_path = OUT_DIR / f"{label}.mp4"
                if final_path.exists():
                    final_path.unlink()
                shutil.move(str(clips[0]), str(final_path))
                shutil.rmtree(attempt_dir, ignore_errors=True)
                summary.append((label, seed, score, steps, final_path))
                print(f"  SUCCESS: seed={seed}, return={score:.1f}, steps={steps}")
                print(f"  Video: {final_path.relative_to(ROOT)}")
                accepted = True
                break
            print(f"  seed={seed}: return={score:.1f}; trying next seed")
            shutil.rmtree(attempt_dir, ignore_errors=True)
        if not accepted:
            print(f"  No >=200 episode found in {args.max_attempts} attempts.")
            summary.append((label, None, None, None, None))

    print("\nSHOWCASE SUMMARY (original environment reward)")
    for label, seed, score, steps, path in summary:
        if path:
            print(f"{label:16} seed={seed} return={score:.1f} steps={steps} video={path.name}")
        else:
            print(f"{label:16} no benchmark-success clip found")
    print(f"\nVideos folder: {OUT_DIR}")


if __name__ == "__main__":
    main()
