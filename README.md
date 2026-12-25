# 🚀 Lunar Lander AI — PPO & Reward-Shaping Experiments

An autonomous lunar-lander agent trained with **Proximal Policy Optimization (PPO)** in Gymnasium's `LunarLander-v3`. This project compares four reward designs and studies how reward shaping changes learned behavior—including reward hacking.

## Project highlights

- Four trained PPO policies: baseline, time penalty, hover bonus, and fixed-state reward.
- 16 parallel training environments per experiment.
- Default training budget: 1,000,000 timesteps per model.
- Deterministic evaluation in the original environment, with custom reward shaping switched off.
- Automated evaluation dashboard and episode-level CSV export.
- Optional Pygame visualization and recorded evaluation videos.

## Reward experiments

| Mode | Custom reward modification | What it investigates |
|---|---|---|
| `none` | No modification | Baseline PPO behavior |
| `time` | Subtracts 0.05 each step | Whether a time cost encourages faster completion |
| `hover` | Adds 1.0 while upright and slow | Reward hacking: the agent may optimize hovering instead of landing |
| `fixed` | Rewards entering the upright-and-slow state, then subtracts 0.05 per step | Whether rewarding state transitions changes behavior |

The `hover` mode is intentionally flawed as an experiment. It rewards a state, not necessarily successful completion of the task.

## Repository structure

```text
lunar-lander-rl/
├── models/                 # Four trained PPO checkpoints
├── results/                # Generated CSV and dashboard output
├── videos/                 # Optional recorded demonstrations
├── train.py                # PPO training
├── rewards.py              # Custom reward wrapper
├── evaluate_all.py         # Same-seed evaluation + dashboard
├── watch.py                # Evaluate one model and record videos
├── realistic.py            # Pygame visualization
├── random_crash.py         # Random-action baseline
├── requirements.txt
└── README.md
```

## Setup (Python 3.10+)

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

The included checkpoints are already trained, so you can evaluate them without retraining.

### Evaluate all four models

```bash
python evaluate_all.py --episodes 100 --seed 1000
```

This generates:

- `results/evaluation_results.csv` — one row per model per episode.
- `results/evaluation_dashboard.png` — average reward, benchmark success rate, average episode length, and reward distributions.

After generating the dashboard, add it to Git so visitors can see the comparison directly in the repository:

```bash
git add results/evaluation_dashboard.png
```

![Evaluation dashboard](results/evaluation_dashboard.png)

All models use the same sequence of environment seeds. Evaluation uses the original `LunarLander-v3` reward function, not the custom training wrapper.

### Train a model again

```bash
python train.py --reward none --seed 0
python train.py --reward time --seed 0
python train.py --reward hover --seed 0
python train.py --reward fixed --seed 0
```

Training defaults to 1,000,000 timesteps. For a shorter test run, add `--steps 100000`.

### Watch a model and record video

```bash
python watch.py models/ppo_fixed_seed0
```

### Launch the enhanced visualization

```bash
python realistic.py models/ppo_fixed_seed0
```

The model argument accepts the path without the `.zip` extension.

## Evaluation metric

The dashboard uses **episode return ≥ 200** as the commonly used LunarLander solved benchmark. The reported success rate is the percentage of evaluation episodes reaching that threshold. It is a benchmark score proxy; it is not a separate physical-contact detector. Compare average reward and the full reward distribution alongside the success rate.

## Important interpretation note

`ep_rew_mean` during training includes the custom reward modifications. `evaluate_all.py` evaluates each saved policy with the reward wrapper disabled, so the comparison uses the environment's original reward. The policy ZIP files do not contain complete per-update training histories, so training reward curves cannot be reconstructed from these checkpoints alone.

## Future work

- Repeat experiments across multiple training seeds and report mean ± standard deviation.
- Add a true landing-state detector using lander and leg-contact state.
- Compare PPO with A2C or DQN where appropriate.
- Save TensorBoard/Monitor logs during future training runs.
- Add ablation studies for reward coefficients.

---

Built with Python, Gymnasium, Stable-Baselines3, PPO, NumPy, Matplotlib, and Pygame.

## 🎬 Create a Successful-Landing Video Showcase

Generate one benchmark-successful evaluation clip for each trained agent (without retraining):

```bash
python create_showcase.py --max-attempts 30
```

The script tests deterministic episodes on consecutive environment seeds and keeps the first clip per model with an original-environment episode return of at least 200. Clips are saved in `videos/showcase/`. If a model does not reach the benchmark within the configured attempts, the script reports that honestly rather than fabricating a successful result.

For a quick interactive view of a trained agent, run:

```bash
python realistic.py ppo_fixed_seed0
```
---

## 📊 Experimental Results

All four PPO agents were evaluated over 100 episodes using the original LunarLander reward function.

| Agent | Average Reward | Benchmark Success |
|---|---:|---:|
| Baseline | 255.24 | 99% |
| Time Penalty | 265.08 | 100% |
| Hover Bonus | -29.68 | 0% |
| Fixed-State | **268.29** | **100%** |

### Evaluation Dashboard

![Evaluation Dashboard](results/evaluation_dashboard.png)

### Key Findings

- Fixed-State achieved the highest average reward.
- Time Penalty achieved a 100% benchmark success rate.
- Hover Bonus failed, demonstrating the risks of poorly designed reward functions.

*Benchmark success means episode reward ≥ 200, not independently verified physical landing.*

## 🎬 Agent Demonstrations

| Agent | Demo |
|---|---|
| Baseline | [Watch video](videos/showcase/baseline_none.mp4) |
| Time Penalty | [Watch video](videos/showcase/time_penalty.mp4) |
| Fixed-State | [Watch video](videos/showcase/fixed_state.mp4) |

The Hover Bonus agent did not achieve the benchmark in 30 showcase attempts.
