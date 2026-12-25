"""Evaluate all saved LunarLander PPO models on identical episode seeds.

Run from the repository root:
    python evaluate_all.py --episodes 100 --seed 1000

Models are evaluated in the original LunarLander-v3 environment, without
custom reward shaping. A benchmark success is an episode return >= 200.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODELS = {
    "Baseline (none)": "ppo_none_seed0.zip",
    "Time penalty": "ppo_time_seed0.zip",
    "Hover bonus": "ppo_hover_seed0.zip",
    "Fixed-state reward": "ppo_fixed_seed0.zip",
}
SUCCESS_THRESHOLD = 200.0


def evaluate_model(label: str, model_path: Path, episodes: int, seed: int):
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    model = PPO.load(str(model_path), device="cpu")
    env = gym.make("LunarLander-v3")
    records = []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            total_reward = 0.0
            length = 0
            terminated = truncated = False
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
                total_reward += float(reward)
                length += 1
            records.append({
                "model": label,
                "model_file": model_path.name,
                "episode": episode + 1,
                "environment_seed": seed + episode,
                "episode_reward": round(total_reward, 4),
                "episode_length": length,
                "benchmark_success": int(total_reward >= SUCCESS_THRESHOLD),
            })
    finally:
        env.close()
    return records


def write_csv(records, path: Path):
    fields = list(records[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def make_dashboard(records, episodes: int, seed: int, output: Path):
    labels = list(MODELS.keys())
    grouped = {label: [r for r in records if r["model"] == label] for label in labels}
    means = [np.mean([r["episode_reward"] for r in grouped[x]]) for x in labels]
    success = [100 * np.mean([r["benchmark_success"] for r in grouped[x]]) for x in labels]
    lengths = [np.mean([r["episode_length"] for r in grouped[x]]) for x in labels]
    reward_sets = [[r["episode_reward"] for r in grouped[x]] for x in labels]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Lunar Lander PPO — Evaluation Dashboard", fontsize=18, fontweight="bold")
    x = np.arange(len(labels))
    short_labels = ["None", "Time", "Hover", "Fixed"]

    axes[0, 0].bar(x, means)
    axes[0, 0].set_title("Average episode reward")
    axes[0, 0].set_ylabel("Reward (higher is better)")
    axes[0, 0].set_xticks(x, short_labels)
    axes[0, 0].axhline(SUCCESS_THRESHOLD, linestyle="--", linewidth=1, label="200-point benchmark")
    axes[0, 0].legend()

    axes[0, 1].bar(x, success)
    axes[0, 1].set_title("Benchmark success rate")
    axes[0, 1].set_ylabel("Episodes scoring ≥ 200 (%)")
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].set_xticks(x, short_labels)

    axes[1, 0].bar(x, lengths)
    axes[1, 0].set_title("Average episode length")
    axes[1, 0].set_ylabel("Environment steps")
    axes[1, 0].set_xticks(x, short_labels)

    axes[1, 1].boxplot(reward_sets, labels=short_labels, showmeans=True)
    axes[1, 1].set_title("Episode reward distribution")
    axes[1, 1].set_ylabel("Episode reward")

    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.015,
             f"{episodes} episodes per model | shared seed range: {seed}–{seed + episodes - 1} | "
             "original environment rewards; success threshold = 200",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per model (default: 100)")
    parser.add_argument("--seed", type=int, default=1000, help="First environment seed (default: 1000)")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")

    RESULTS_DIR.mkdir(exist_ok=True)
    all_records = []
    for label, filename in MODELS.items():
        print(f"Evaluating {label} ({filename}) ...")
        rows = evaluate_model(label, MODEL_DIR / filename, args.episodes, args.seed)
        all_records.extend(rows)
        rewards = [r["episode_reward"] for r in rows]
        rate = 100 * np.mean([r["benchmark_success"] for r in rows])
        print(f"  mean reward: {np.mean(rewards):.2f} | benchmark success: {rate:.1f}%")

    csv_path = RESULTS_DIR / "evaluation_results.csv"
    png_path = RESULTS_DIR / "evaluation_dashboard.png"
    write_csv(all_records, csv_path)
    make_dashboard(all_records, args.episodes, args.seed, png_path)
    print("\nEvaluation complete.")
    print(f"CSV: {csv_path.relative_to(ROOT)}")
    print(f"Dashboard: {png_path.relative_to(ROOT)}")
    print("Success means episode return >= 200; it is a benchmark metric, not a visual landing detector.")


if __name__ == "__main__":
    main()
