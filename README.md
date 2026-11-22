# 🎓 Reinforcement Learning — Practical Course (2025)

[![CI](https://github.com/denis-samatov/reinforcement-learning-course/actions/workflows/ci.yml/badge.svg)](https://github.com/denis-samatov/reinforcement-learning-course/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A reinforcement learning course with 17 theory notes and code for selected sessions,
from Monte Carlo and Q-learning to policy gradients and a small RLHF exercise. The
`code/16_dpo/` and `code/17_final_project/` directories currently contain plans rather
than runnable implementations. Licensed under [MIT](LICENSE).

> **Goal:** Understand and implement the core reinforcement learning (RL) algorithms —
> from MDPs and the Bellman equations through RLHF (PPO, DPO).
> **Planned format:** 10 one-hour coding sessions. Eight directories currently contain Python scripts; the final two are outlines.

---

<p align="center">
  <a href="notes/README.md"><img alt="Theory notes" src="https://img.shields.io/badge/Theory%20notes-6D28D9?style=for-the-badge" height="32"></a>
  <a href="code/08_mc_vs_td/mc_td_demo.ipynb"><img alt="Monte Carlo vs TD" src="https://img.shields.io/badge/Monte%20Carlo%20vs%20TD-1D4ED8?style=for-the-badge" height="32"></a>
  <a href="code/10_deep_q_network/README.md"><img alt="Deep Q-learning" src="https://img.shields.io/badge/Deep%20Q--learning-0F766E?style=for-the-badge" height="32"></a>
  <a href="code/15_rlhf_basics/rlhf_live_seminar.ipynb"><img alt="RLHF seminar" src="https://img.shields.io/badge/RLHF%20seminar-A12855?style=for-the-badge" height="32"></a>
</p>

<details>
<summary>Choose a practice track</summary>

| If you want to practice | Start here |
| --- | --- |
| Comparing two value-estimation methods | [Monte Carlo vs TD](code/08_mc_vs_td/README.md) |
| Translating the Bellman update into code | [Q-learning walkthrough](code/09_q_learning_bellman/README.md) |
| Updating policies directly | [Policy-gradient exercise](code/11_policy_gradient/README.md) |
| Working through an RLHF example | [RLHF seminar guide](code/15_rlhf_basics/README.md) |

</details>

## 📘 Overview

| Parameter | Description |
|-----------|-----------|
| **Period** | October 20 → December 28, 2025 |
| **Cadence** | 1 session per week (10 sessions × 60 minutes) |
| **Session format** | 10 min theory → 40 min code/experiment → 10 min discussion |
| **Tools** | `python 3.10`, `gymnasium`, `torch`, `numpy`, `matplotlib`, `stable-baselines3`, `trl`, `wandb` |
| **Assessment** | mini-homework after each session + a final mini-project |
| **Resources** | CPU / GPU (recommended), `venv` environment |

---

## 🚀 Setup

### 1. Clone the repository

```bash
git clone https://github.com/denis-samatov/reinforcement-learning-course.git
cd reinforcement-learning-course
```

### 2. Create and activate a virtual environment

Using a virtual environment to isolate dependencies is recommended.

```bash
# Create the environment
python3 -m venv venv

# Activate on macOS/Linux
source venv/bin/activate

# Activate on Windows
venv\Scripts\activate
```

### 3. Install dependencies

`requirements.txt` installs the base environment. Several advanced sessions need
additional packages such as PyTorch or Box2D; check the session README and imports
before running one. The full course has not been validated in one environment.

```bash
pip install -r requirements.txt
```

## 🗂️ Project structure

- **`code/`**: hands-on code for each session, grouped by topic. Each subfolder
  contains Python scripts (`.py`) and/or interactive notebooks (`.ipynb`).
- **`notes/md/`**: the 17 theory notes; [`notes/README.md`](notes/README.md) maps them to coding sessions.
- **`.gitignore`**: tells Git which files/folders to ignore.
- **`README.md`**: this file — the main course overview.
- **`requirements.txt`**: Python dependencies for the project.

## ⚡ Running the examples

Each session in `code/` has its own set of scripts and notebooks.

**Running a Python script:**

1. Go to the relevant session's folder.
2. Run the main script.

```bash
# Example for session 8
cd code/08_mc_vs_td/
python mc_td_algorithm.py
```

**Running a Jupyter Notebook:**

1. Make sure Jupyter is installed (`pip install jupyter`).
2. Launch Jupyter Lab or Notebook from the project root.
3. Navigate to the relevant folder in the Jupyter interface and open the `.ipynb` file.

```bash
jupyter lab
```

> **Important:** Make sure the Jupyter kernel uses the virtual environment you created
> (`venv`), so all dependencies are available.

---

## 🗓️ Session plan (October → December 2025)

> **Note on numbering:** the `#` column below uses this table's original planning order (1-10). The actual `code/` directories are numbered 08-17 and don't line up 1:1 with these rows — some environments also changed during implementation (e.g. the DQN session below lists CartPole-v1, but `code/10_deep_q_network/` implements it on LunarLander-v2). See [`notes/README.md`](notes/README.md) for the accurate note-to-code-directory mapping.

| # | Topic | Key concepts | Practice |
|---|------|------------------|-----------|
| **1** | Intro to RL and MDPs | agent–environment–reward, `V`/`Q` functions, Bellman equations | `CartPole-v1` (random policy, MC estimation) |
| **2** | Dynamic Programming | Policy / Value Iteration, GPI | `GridWorld` — visualizing `V(s)` |
| **3** | Monte Carlo and TD | Sarsa, Q-Learning, ε-greedy | `FrozenLake-v1` (on/off-policy) |
| **4** | DQN and extensions | Target network, Replay, Double/Dueling DQN | `CartPole-v1` — PyTorch implementation |
| **5** | Policy Gradients, REINFORCE | PG theorem, baseline, entropy | `LunarLander-v2` — PG with baseline |
| **6** | Actor–Critic, A2C, and SAC (concept) | GAE, A2C, max-entropy RL | `CartPole`, `Pendulum-v1` |
| **7** | PPO and TRPO | surrogate objective, clipping, KL control | `Pendulum-v1` — PPO (SB3) |
| **8** | RLHF: SFT → RM → PPO | KL penalty, stability and drift | `trl` — PPO fine-tune on toy data |
| **9** | Reward Modeling and DPO | binary RM, DPO update | `trl.DPOTrainer` — PPO vs DPO comparison |
| **10** | Final project and safety | reward/KL/safety metrics, report | Mini RLHF pipeline (SFT + RM + PPO / DPO) |

---

## 🗂️ Session structure

Session folders vary. Inspect the files in each folder before following its README;
some advanced-session commands are exercise plans for scripts that are not yet present.
In particular, `code/16_dpo/` and `code/17_final_project/` have no Python scripts.

Coding sessions are numbered 08-17 (see [`notes/README.md`](notes/README.md) for how each note maps to its coding session — notes 01-07 are theory-only, with no matching code directory).

---

## 🎯 Planned learning outcomes

| Session | Outcome |
|----------|------------|
| 1 | Formalizes MDPs, explains `V`, `Q`, `π` |
| 2 | Implements Value / Policy Iteration and analyzes convergence |
| 3 | Implements Sarsa and Q-Learning, tunes ε-greedy |
| 4 | Builds a DQN (PyTorch), adds Double / Dueling |
| 5 | Derives the PG formulas, reduces variance (baseline/entropy) |
| 6 | Runs A2C, understands GAE and the max-entropy idea |
| 7 | Tunes PPO (clip / KL / entropy), compares against A2C |
| 8 | Understands the RLHF pipeline and the role of the KL penalty |
| 9 | Trains a Reward Model and performs a DPO update |
| 10 | Assembles a mini-RLHF pipeline and evaluates its metrics |

---

## 💡 Final projects and research directions

1. **Mini-RLHF** — fine-tuning an LLM on short instructions: SFT → RM (200–500 pairs)
   → PPO / DPO.
2. **PPO vs DPO** — analyzing stability and resource cost across different `β`, `LR`,
   `batch_size`.
3. **RL + Human Scoring** — manual scoring of trajectories and measuring policy drift.

---

## 📚 Recommended reading

| Source | Content |
|-----------|-------------|
| **Sutton & Barto** — *Reinforcement Learning: An Introduction* | the classic reference (MDPs, DP, TD, PG) |
| **Maxim Lapan** — *Deep RL Hands-On* | practical PyTorch implementations |
| **Andrea Lonza** — *RL Algorithms with Python* | SARSA, Q-Learning, PPO, TRPO, DDPG / TD3 |
| **RL Theory Book** — Forts & Mills | rigorous derivations of PG, PPO, GAE |
| **Hugging Face TRL Docs** | RLHF, PPO, DPO, ORPO — modern pipelines |

---

> 💬 Built on ideas from **Sutton & Barto**, **Lapan**, **Lonza**, **RL Theory Book**,
> and **Hugging Face TRL**.
> Author: *Denis Samatov, TPU / 2025*
>
> 📂 This repository includes:
> — study notes (formulas, visualizations)
> — hands-on notebooks with code
> — demos and mini-MDP examples
> — selected RL and RLHF exercises
>
> 🧭 Goal: bridge **academic RL** and **applied Deep RL / RLHF**.


## Reproducible session environments and acceptance

Base tabular/DP/toy sessions: `pip install -r requirements.txt`. PyTorch sessions
10/12/14 additionally use `pip install -r requirements-torch.txt`. LunarLander and
BipedalWalker sessions 10/11/14 require `pip install -r requirements-box2d.txt` and
the Box2D build prerequisites for your platform. Gymnasium is used on all supported
Python versions; legacy Gym is not an alternative import for these scripts.
LunarLander examples use Gymnasium's maintained `LunarLander-v3` registration.

Offline mathematical/initialization checks: `MPLBACKEND=Agg python -m pytest tests -q`.
These check identical initial weights for equal DQN/A2C seeds, a hand-computed terminal
TD target and a known tiny-MDP Bellman fixed point. They are not learning-curve studies.
Session 15 is a fixed-response **tabular policy-gradient toy**, not LLM training or PPO-Clip;
its historical `ppo_train` function name is kept for existing notebook callers.
The formula and omissions are documented in `code/15_rlhf_basics/README.md`.

Sessions 16/17 remain exercises. Runnable DPO/final-project scripts are not promised.
Their acceptance requires a chosen model/data environment, held-out evaluation, logged
seeds/budgets and a separately approved training run. Do not substitute toy success for it.

### Locked offline contract profile

For the Python 3.13 software checks, install `requirements-execution.txt` in a fresh venv
with `pip install --require-hashes -r requirements-execution.txt`, then run `python -m pytest tests -q`.
Regenerate with `uv pip compile requirements-execution.in --python-version 3.13 --generate-hashes --output-file requirements-execution.txt`.
This profile covers CartPole/Pendulum and tiny tabular mathematical checks. Box2D remains a
separate optional profile; no whole-course learning-curve reproduction or environment-wide
platform qualification follows from these short tests.

### Safe checkpoint contract

DQN, REINFORCE, A2C and PPO now save configuration metadata as primitive dictionaries beside
state dictionaries. Loading explicitly uses `weights_only=True` and the agent's target device;
construct the matching architecture before loading. Optimizer state is preserved only in the
lessons that already saved it; these are parameter checkpoints, not full RNG/environment or
mid-episode training-resume snapshots. Historical checkpoints containing pickled Config objects
are rejected by current safe loading. Do not disable safe loading for an unknown checkpoint;
recreate a new checkpoint from trusted source/training in a separately controlled environment.
The offline tests verify new-format state restoration on tiny CPU networks; they do not establish
LunarLander/Pendulum learning performance. REINFORCE and PPO seed network initialization too.

The maintained optional Torch profile requires Python 3.11+ and Torch >=2.13; the locked
qualification environment uses Python 3.13/Torch2.15. The base tabular profile remains separate.
