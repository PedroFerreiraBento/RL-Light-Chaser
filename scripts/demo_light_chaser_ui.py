"""Light Chaser UI demo using Arcade renderer.

Usage:
  python -m scripts.demo_light_chaser_ui

This will open a window with background and five buttons. Click to cycle
button state: normal -> success -> fail -> normal. Press 'R' to reset.
"""
from __future__ import annotations

from src.engine.light_chaser_renderer import run_demo


if __name__ == "__main__":
    run_demo()
