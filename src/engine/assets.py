"""Asset loader for Light Chaser (Stack A).

Centralizes paths to images stored under `assets/images/`.
"""
from __future__ import annotations

import os
from pathlib import Path

# Base path for images now under assets/images (project root relative)
MODULE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = (MODULE_DIR.parent.parent / "assets" / "images").resolve()

# Image file names expected:
BACKGROUND = IMAGES_DIR / "background.png"
BUTTON_NORMAL = IMAGES_DIR / "button.png"
BUTTON_SUCCESS = IMAGES_DIR / "success-button.png"
BUTTON_FAIL = IMAGES_DIR / "fail-button.png"


def assert_assets_exist() -> None:
    missing = [p for p in [BACKGROUND, BUTTON_NORMAL, BUTTON_SUCCESS, BUTTON_FAIL] if not p.exists()]
    if missing:
        details = "\n".join(str(m) for m in missing)
        raise FileNotFoundError(f"Missing required assets:\n{details}")
