![Light Chaser Header](https://capsule-render.vercel.app/api?type=waving&color=0:F5E6C8,50:EED9B6,100:D9C29A&height=220&section=header&text=Light%20Chaser&fontColor=ffffff&desc=Multi-Armed%20Bandits%20visual%20sandbox&descAlignY=65&fontAlignY=40)

![Project Preview](assets/images/project_preview.png)

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B%20%7C%203.12-blue?logo=python" />
  <img alt="Arcade" src="https://img.shields.io/badge/Arcade-3.x-6aa84f" />
  <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows%20%7C%20Cross--platform-lightgrey" />
  <img alt="License" src="https://img.shields.io/badge/License-The%20Unlicense-brightgreen" />
</p>

Light Chaser is a tiny Reinforcement Learning sandbox for Multi‑Armed Bandits. You get a screen with five colored buttons. Each button has an unknown reward probability. The agent learns only from trial and error: click a button, observe reward (or not), update beliefs, repeat.

## 🎮 Overview

- Each round is independent: choose one button (action) and get reward 1/0.
- No environment state transitions (stateless environment).
- Learning comes entirely from the history of observed outcomes.

Basic loop:

1. Agent selects a button (action).
2. Environment returns reward 1 or 0.
3. Agent updates its internal belief for that arm.
4. Repeat for many steps — the agent improves its choices.

## 🎯 Goals

Teach the agent to:

- Identify the best arm on average.
- Maximize cumulative reward.
- Balance exploration (try uncertain arms) vs. exploitation (pick the best-known arm).

## ⚙️ Core dynamics

### 1) Stateless environment

- No global state that evolves.
- Each round is independent.
- Learning comes from observed rewards.

### 2) Agent memory

- Counts per arm, running means, EMA means.
- Uncertainty notions (UCB) or posterior samples (Thompson).

### 3) Decision making

- Combine current value estimates with some exploration strategy.

### 4) Visual feedback

- Clicked button animates and shows a yellow ring (click).
- Success/fail shown by the button texture color: Green = success, Red = fail, Yellow = normal.
- Blue bars reflect EMA value per arm.

## 🧠 Strategies

### ε‑greedy

- Simple baseline for stationary bandits.
- Works well with a good epsilon schedule.

### UCB (Upper Confidence Bound)

- Explore where uncertainty is high.
- Often converges fast with fewer wasted trials.

### Thompson Sampling

- Bayesian sampling from posteriors over arm success rates.
- Frequently the strongest overall baseline.

## 📏 Tips

1. Start simple with ε‑greedy and a few arms.
2. Always visualize per‑arm mean, EMA, and counts.
3. Test stationary vs. non‑stationary setups; use constant learning rates for the latter.
4. Compare fairly using the same seeds and environment.

## 🚀 What you’ll learn

- The core exploration‑exploitation dilemma in RL.
- How different strategies balance it.
- How to instrument visuals to understand learning dynamics.

## ✨ Features

- Real‑time visual UI built with `arcade` 3.x.
- Five interactive buttons (arms) with success/fail/normal textures:
  - Green = success, Red = fail, Yellow = normal.
- Click rings (always yellow) indicating interactions.
- EMA bars above each button (height ∝ estimated value).
- Per‑button labels below each button:
  - Line 1: `n=## | mean=0.xx`
  - Line 2: `ema=0.xx`
- Top overlay with episode, step, rewards, policy, epsilon and speed.
- Best episode tracker displayed in the overlay.
- Legend box (bottom‑right) explaining visuals and colors.
- Fullscreen toggle (F) and responsive layout on window resize.
- Configuration via `config/bandit.json` (probs, epsilon, dt, episode length, EMA alpha).
- Keyboard shortcuts for speed and epsilon control.

## 🗂️ Project structure

````
RL-Light-Chaser/
├── README.md
├── assets/
│   └── images/              # background.png, success-button.png, fail-button.png, project_preview.png
├── config/
│   └── bandit.json          # bandit config: probs, autoplay
├── scripts/
│   ├── demo_light_chaser_ui.py
│   └── demo_light_chaser_bandit.py
└── src/
    ├── agents/              # Bandit controller, EMA metrics
    ├── engine/              # assets.py, light_chaser_renderer.py (Arcade 3.x)
    ├── utils/               # config loader, logging
    └── viz/                 # (future) charts/overlays

## Requirements

- Python 3.10+ (3.12 recommended)
- Dependencies: `requirements.txt` or `requirements-312.txt`

Setup (PowerShell at repo root):
```powershell
python -m venv .venv
\.\.venv\Scripts\Activate.ps1
# For Python 3.10–3.11
pip install -r requirements.txt
# For Python 3.12
pip install -r requirements-312.txt
````

## Optional: Python 3.12 via pyenv‑win

If you prefer Python 3.12.10 using pyenv‑win:

```powershell
git --version
# If missing: winget install Git.Git

Invoke-WebRequest -UseBasicParsing -Uri "https://raw.githubusercontent.com/pyenv-win/pyenv-win/master/pyenv-win/install-pyenv-win.ps1" -OutFile "./install-pyenv-win.ps1"; &"./install-pyenv-win.ps1"
# reopen PowerShell
pyenv --version

pyenv install 3.12.10
pyenv local 3.12.10
python --version

python -m venv .venv
\.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-312.txt
```

## ▶️ Run

Simple UI:

```powershell
python -m scripts.demo_light_chaser_ui
```

UI + Bandit with autoplay and metrics overlay:

```powershell
python -m scripts.demo_light_chaser_bandit
```

Controls:

- A: toggle autoplay
- [: slow down (increase dt)
- ]: speed up (decrease dt)
- -: decrease epsilon
- =: increase epsilon
- P: switch policy (epsilon_greedy ↔ ucb1 ↔ thompson)
- F: fullscreen toggle
- R: reset state and statistics

## ⚙️ Configuration (bandit)

Edit `config/bandit.json`:

```json
{
  "probs": [0.1, 0.25, 0.05, 0.4, 0.2],
  "rng_seed": 123,
  "autoplay": {
    "enabled": true,
    "epsilon": 0.2,
    "interval_sec": 0.15,
    "episode_length": 500,
    "ema_alpha": 0.1
  }
}
```

## 📚 References

- Sutton & Barto — Reinforcement Learning: An Introduction (Multi‑Armed Bandits).
- Classic posts/papers on UCB and Thompson Sampling.

## 📝 License

This project is released under The Unlicense (public domain dedication). You are free to use, copy, modify, and distribute this software for any purpose.

See the `LICENSE` file for full text or visit [unlicense.org](https://unlicense.org).

![Light Chaser Footer](https://capsule-render.vercel.app/api?type=waving&color=0:D9C29A,50:EED9B6,100:F5E6C8&height=120&section=footer&text=Made%20with%20Arcade%203.x%20%E2%80%A2%20The%20Unlicense&fontColor=ffffff&fontSize=16&)
