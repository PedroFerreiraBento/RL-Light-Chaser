"""Light Chaser bandit-integrated demo.

Usage:
  python -m scripts.demo_light_chaser_bandit

Creates a 5-armed Bernoulli bandit with predefined success probabilities and
opens the Arcade window. Clicking a button pulls the respective arm, shows
success/failure visually, and updates an overlay with counts/means/reward.
"""
from __future__ import annotations

from src.engine.light_chaser_renderer import LightChaserWindow
from src.agents.bandits import BernoulliBanditController
from src.utils.config import load_json_config
from pathlib import Path



def main():
    cfg_path = Path("config/bandit.json")
    cfg = load_json_config(cfg_path) if cfg_path.exists() else {
        "probs": [0.1, 0.25, 0.05, 0.4, 0.2],
        "rng_seed": 123,
        "autoplay": {
            "enabled": True,
            "epsilon": 0.2,
            "interval_sec": 0.15,
            "episode_length": 100,
            "ema_alpha": 0.1,
        },
    }

    autoplay = cfg.get("autoplay", {})
    controller = BernoulliBanditController(
        cfg.get("probs", [0.1, 0.25, 0.05, 0.4, 0.2]),
        rng_seed=cfg.get("rng_seed", None),
        ema_alpha=autoplay.get("ema_alpha", 0.1),
    )

    window = LightChaserWindow(
        controller=controller,
        show_overlay=True,
        autoplay_enabled=autoplay.get("enabled", True),
        autoplay_epsilon=float(autoplay.get("epsilon", 0.2)),
        autoplay_interval_sec=float(autoplay.get("interval_sec", 0.15)),
        autoplay_episode_length=int(autoplay.get("episode_length", 100)),
    )
    import arcade

    arcade.run()


if __name__ == "__main__":
    main()
