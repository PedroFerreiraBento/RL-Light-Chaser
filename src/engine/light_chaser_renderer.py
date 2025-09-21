from __future__ import annotations

"""
Arcade-based renderer for the Light Chaser UI.

It displays:
- Background image from `src/images/background.png`.
- Five button sprites aligned horizontally.
- Button states: normal, success, fail (textures from `src/images/*`).

Interactions (demo mode):
- Left-click on a button toggles its state in sequence: normal -> success -> fail -> normal.
- Press 'R' to reset all to normal.

This module focuses purely on rendering/UX. The RL logic can drive the button
states externally by calling `set_button_state(i, state)`.
"""

import arcade
from dataclasses import dataclass
from typing import List, Literal, Optional
from pathlib import Path
from pyglet.window import key as pygkey

from .assets import (
    assert_assets_exist,
    BACKGROUND,
    BUTTON_NORMAL,
    BUTTON_SUCCESS,
    BUTTON_FAIL,
)
from src.agents.bandits import BernoulliBanditController
from src.utils.logger import CsvLogger

ButtonState = Literal["normal", "success", "fail"]


@dataclass
class Button:
    center_x: float
    center_y: float
    state: ButtonState = "normal"
    sprite: arcade.Sprite | None = None
    last_changed: float = 0.0
    label1: arcade.Text | None = None  # e.g., n=## | mean=0.xx
    label2: arcade.Text | None = None  # e.g., ema=0.xx


class LightChaserWindow(arcade.Window):
    def __init__(
        self,
        width: int = 1000,
        height: int = 700,
        title: str = "Light Chaser",
        controller: Optional[BernoulliBanditController] = None,
        show_overlay: bool = True,
        autoplay_enabled: bool = False,
        autoplay_epsilon: float = 0.2,
        autoplay_interval_sec: float = 0.15,
        autoplay_episode_length: int = 100,
        policy: str = "epsilon_greedy",  # or: "ucb1", "thompson"
        ucb_c: float = 1.414,
        log_csv_path: str | None = None,
    ):
        super().__init__(width=width, height=height, title=title, resizable=True)
        arcade.set_background_color(arcade.color.BLACK)
        assert_assets_exist()

        # Background as a Sprite
        self.background = arcade.Sprite(str(BACKGROUND))
        self.background.center_x = width / 2
        self.background.center_y = height / 2
        # Fit background to window
        self.background.width = width
        self.background.height = height

        # Layout parameters to be reused on resize
        self._button_count = 5
        self._button_margin = 36
        self._button_center_y_ratio = 0.45  # 45% up from bottom

        # Create five buttons centered horizontally (scaled to fit nicely)
        # Move closer to the center of the screen
        y = height * self._button_center_y_ratio
        margin = self._button_margin
        temp = arcade.Sprite(str(BUTTON_NORMAL))
        bw, bh = temp.width, temp.height
        target_bw = min(140.0, width * 0.12)  # keep within screen
        btn_scale = target_bw / bw
        scaled_bw = bw * btn_scale
        scaled_bh = bh * btn_scale
        total_w = self._button_count * scaled_bw + (self._button_count - 1) * margin
        start_x = (width - total_w) / 2 + scaled_bw / 2

        self.buttons: List[Button] = []
        for i in range(self._button_count):
            cx = start_x + i * (scaled_bw + margin)
            b = Button(center_x=cx, center_y=y, state="normal")
            b.sprite = arcade.Sprite(str(BUTTON_NORMAL))
            b.sprite.center_x = cx
            b.sprite.center_y = y
            b.sprite.scale = btn_scale
            # Create labels under each button
            label_x = cx - 60  # small left offset to keep within button area
            b.label1 = arcade.Text(text="", x=label_x, y=y - (scaled_bh / 2) - 24, color=arcade.color.WHITE, font_size=11)
            b.label2 = arcade.Text(text="", x=label_x, y=y - (scaled_bh / 2) - 40, color=arcade.color.LIGHT_GRAY, font_size=11)
            self.buttons.append(b)

        # Texture cache
        self._tex_normal = arcade.load_texture(str(BUTTON_NORMAL))
        self._tex_success = arcade.load_texture(str(BUTTON_SUCCESS))
        self._tex_fail = arcade.load_texture(str(BUTTON_FAIL))

        # Pre-create Text objects for overlay (avoid draw_text performance warning)
        self._txt_header = arcade.Text(
            text="",
            x=10,
            y=self.height - 30,
            color=arcade.color.WHITE,
            font_size=14,
        )
        self._txt_line1 = arcade.Text(text="", x=10, y=self.height - 54, color=arcade.color.WHITE, font_size=14)
        self._txt_line2 = arcade.Text(text="", x=10, y=self.height - 76, color=arcade.color.WHITE, font_size=14)
        self._txt_status = arcade.Text(text="", x=10, y=self.height - 98, color=arcade.color.GRAY, font_size=12)

        # Bandit controller (optional)
        self.controller: Optional[BernoulliBanditController] = controller
        self.show_overlay = show_overlay
        self._last_reward: float = 0.0
        # Autoplay configuration/state
        self.autoplay_enabled = autoplay_enabled
        self.autoplay_epsilon = float(autoplay_epsilon)
        self.autoplay_interval_sec = float(autoplay_interval_sec)
        self.autoplay_episode_length = int(autoplay_episode_length)
        self._accum_time = 0.0
        self.episode = 1
        self.step_in_episode = 0
        self.episode_reward = 0.0
        self.policy = policy
        self.ucb_c = float(ucb_c)
        self._logger: CsvLogger | None = CsvLogger(Path(log_csv_path)) if log_csv_path else None
        # Simple success particles (list of dicts with x,y,ttl,r)
        self._particles = []  # type: list[dict]
        self._elapsed = 0.0
        # Track best episode stats
        self.best_episode_reward: float = 0.0
        self.best_episode_number: int = 0

    # ---- public API ----
    def set_button_state(self, index: int, state: ButtonState) -> None:
        assert 0 <= index < len(self.buttons), "Invalid button index"
        self.buttons[index].state = state
        self._apply_state_texture(self.buttons[index])

    def reset_all(self) -> None:
        for b in self.buttons:
            b.state = "normal"
            self._apply_state_texture(b)
            b.last_changed = self._elapsed
        # Clear transient visuals and HUD numbers
        self._particles.clear()
        self._last_reward = 0.0
        # Reset controller stats if available and episode counters
        if self.controller is not None and hasattr(self.controller, "reset"):
            try:
                self.controller.reset()
            except Exception:
                pass
        self.episode_reward = 0.0
        self.step_in_episode = 0

    # ---- internal helpers ----
    def _apply_state_texture(self, b: Button) -> None:
        if not b.sprite:
            return
        if b.state == "normal":
            b.sprite.texture = self._tex_normal
        elif b.state == "success":
            b.sprite.texture = self._tex_success
        elif b.state == "fail":
            b.sprite.texture = self._tex_fail

    def _draw_overlay(self) -> None:
        if not self.show_overlay:
            return
        # Add extra top margin for texts and expand panel so content fits
        y_base = self.height - 70
        # Translucent panel for contrast (with side margins)
        panel_height = 120
        left_margin = 10
        right_margin = self.width - 10
        top = y_base + 20
        bottom = top - panel_height
        arcade.draw_lrbt_rectangle_filled(
            left=left_margin,
            right=right_margin,
            bottom=bottom,
            top=top,
            color=(0, 0, 0, 140),
        )
        # Header (short and styled)
        self._txt_header.text = "Light Chaser  —  R: Reset  |  A: Autoplay  |  P: Policy  |  [ ]: Speed  |  -/=: Eps"
        self._txt_header.x = left_margin + 10
        self._txt_header.y = y_base + 10
        self._txt_header.draw()

        if self.controller is not None:
            metrics = self.controller.get_metrics()
            y2 = y_base - 10
            self._txt_line1.text = (
                f"Episode: {self.episode}   Step: {self.step_in_episode}/{self.autoplay_episode_length}   Ep Reward: {self.episode_reward:.0f}"
            )
            self._txt_line1.x = left_margin + 10
            self._txt_line1.y = y2
            self._txt_line1.draw()

            # Per-button stats line + bars (EMA height)
            y3 = y2 - 20
            self._txt_line2.text = (
                f"Total: {metrics.total_reward:.0f}   Last: {self._last_reward:.0f}   Policy: {self.policy}   Eps: {self.autoplay_epsilon:.2f}   dt: {self.autoplay_interval_sec:.2f}s"
                f"   Best: Ep {self.best_episode_number} ({self.best_episode_reward:.0f})"
            )
            self._txt_line2.x = left_margin + 10
            self._txt_line2.y = y3
            self._txt_line2.draw()

            # Autoplay status line
            y4 = y3 - 20
            status = "ON" if self.autoplay_enabled else "OFF"
            # Correct color legend and descriptions (rings are always click=yellow)
            self._txt_status.text = (
                f"Autoplay: {status}   Bars: EMA (estimated value)   Rings: Click=Yellow   Buttons: Normal=Yellow  Success=Green  Fail=Red"
            )
            self._txt_status.x = left_margin + 10
            self._txt_status.y = y4
            self._txt_status.color = arcade.color.GOLD
            self._txt_status.draw()

    # ---- arcade callbacks ----
    def on_draw(self):
        self.clear()
        # Arcade 3.0: draw sprites via helper
        if self.background:
            arcade.draw_sprite(self.background)
        for b in self.buttons:
            if b.sprite:
                arcade.draw_sprite(b.sprite)

        # Draw simple bars above buttons (EMA as height)
        if self.controller is not None:
            metrics = self.controller.get_metrics()
            for i, b in enumerate(self.buttons):
                ema = metrics.ema_means[i] if i < len(metrics.ema_means) else 0.0
                h = max(0.0, min(1.0, float(ema))) * 120.0
                x = b.center_x
                y = b.center_y + (b.sprite.height if b.sprite else 64) / 2 + 10
                bw = 18
                bh = max(2, h)
                left = x - bw / 2
                right = x + bw / 2
                bottom = (y + h / 2) - bh / 2
                top = bottom + bh
                arcade.draw_lrbt_rectangle_filled(left, right, bottom, top, arcade.color.SKY_BLUE)

        # Draw per-button labels (requires controller metrics)
        if self.controller is not None:
            metrics = self.controller.get_metrics()
            for i, b in enumerate(self.buttons):
                if b.label1 and b.label2:
                    n = metrics.counts[i] if i < len(metrics.counts) else 0
                    mean = (metrics.means[i] if i < len(metrics.means) else 0.0)
                    ema = (metrics.ema_means[i] if i < len(metrics.ema_means) else 0.0)
                    b.label1.text = f"n={n} | mean={mean:.2f}"
                    b.label2.text = f"ema={ema:.2f}"
                    b.label1.draw()
                    b.label2.draw()

        # HUD / overlay (top panel)
        self._draw_overlay()

        # Legend box (bottom-right)
        legend_w, legend_h = 360, 88
        lm = 10
        left = self.width - legend_w - lm
        right = self.width - lm
        bottom = lm
        top = bottom + legend_h
        arcade.draw_lrbt_rectangle_filled(left, right, bottom, top, (0, 0, 0, 120))
        # Legend texts
        legend_x = left + 10
        legend_y = top - 18
        t1 = arcade.Text("Legend", x=legend_x, y=legend_y, color=arcade.color.GOLD, font_size=12)
        t1.draw()
        l2 = arcade.Text("Bars: EMA (estimated arm value)", x=legend_x, y=legend_y - 18, color=arcade.color.LIGHT_GRAY, font_size=12)
        l3 = arcade.Text("Rings: Click=Yellow", x=legend_x, y=legend_y - 36, color=arcade.color.LIGHT_GRAY, font_size=12)
        l4 = arcade.Text("Buttons: Normal=Yellow  Success=Green  Fail=Red", x=legend_x, y=legend_y - 54, color=arcade.color.LIGHT_GRAY, font_size=12)
        l2.draw(); l3.draw(); l4.draw()

        # Improve contrast for per-button labels with a small background panel
        if self.controller is not None:
            for b in self.buttons:
                if b.label1 and b.label2:
                    # background rectangle around labels (fixed width for simplicity)
                    bg_w = 140
                    left_bg = b.center_x - bg_w / 2
                    right_bg = b.center_x + bg_w / 2
                    top_bg = b.label1.y + 14
                    bottom_bg = b.label2.y - 2
                    arcade.draw_lrbt_rectangle_filled(left_bg, right_bg, bottom_bg, top_bg, (0, 0, 0, 110))
                    # redraw labels on top of bg
                    b.label1.draw()
                    b.label2.draw()

        # Draw particles (success effects)
        for p in list(self._particles):
            arcade.draw_circle_outline(p["x"], p["y"], p["r"], p["color"], 3)

    def on_mouse_press(self, x: float, y: float, button: int, modifiers: int):
        if button != arcade.MOUSE_BUTTON_LEFT:
            return
        # Cycle state for the clicked button
        for b in self.buttons:
            if b.sprite and b.sprite.collides_with_point((x, y)):
                if self.controller is None:
                    # demo cycle only
                    b.state = self._next_state(b.state)
                    self._apply_state_texture(b)
                    b.last_changed = self._elapsed
                    # click ring (always yellow)
                    self._spawn_particles(b.center_x, b.center_y, arcade.color.YELLOW)
                else:
                    # Pull bandit arm according to button index
                    idx = self.buttons.index(b)
                    success, r = self.controller.pull(idx)
                    self._last_reward = r
                    b.state = "success" if success else "fail"
                    self._apply_state_texture(b)
                    b.last_changed = self._elapsed
                    # rings represent clicks; keep yellow for consistency
                    self._spawn_particles(b.center_x, b.center_y, arcade.color.YELLOW)
                break

    def on_key_press(self, symbol: int, modifiers: int):
        if symbol in (pygkey.R,):
            self.reset_all()
        elif symbol in (pygkey.A,):
            self.autoplay_enabled = not self.autoplay_enabled
        elif symbol in (pygkey.BRACKETRIGHT,):  # ] faster (smaller interval)
            self.autoplay_interval_sec = max(0.01, self.autoplay_interval_sec * 0.8)
        elif symbol in (pygkey.BRACKETLEFT,):  # [ slower (larger interval)
            self.autoplay_interval_sec = min(2.0, self.autoplay_interval_sec * 1.25)
        elif symbol in (pygkey.EQUAL,):  # = increase epsilon
            self.autoplay_epsilon = min(1.0, self.autoplay_epsilon + 0.05)
        elif symbol in (pygkey.MINUS,):  # - decrease epsilon
            self.autoplay_epsilon = max(0.0, self.autoplay_epsilon - 0.05)
        elif symbol in (pygkey.P,):  # cycle policies
            self.policy = {
                "epsilon_greedy": "ucb1",
                "ucb1": "thompson",
                "thompson": "epsilon_greedy",
            }.get(self.policy, "epsilon_greedy")
        elif symbol in (pygkey.F,):  # toggle fullscreen
            self.set_fullscreen(not self.fullscreen)

    def on_resize(self, width: int, height: int):
        """Relayout background, buttons and labels when window is resized."""
        super().on_resize(width, height)
        # Background fits window
        self.background.center_x = width / 2
        self.background.center_y = height / 2
        self.background.width = width
        self.background.height = height

        # Recompute button geometry
        temp = arcade.Sprite(str(BUTTON_NORMAL))
        bw, bh = temp.width, temp.height
        target_bw = min(140.0, width * 0.12)
        btn_scale = target_bw / bw if bw > 0 else 1.0
        scaled_bw = bw * btn_scale
        scaled_bh = bh * btn_scale
        margin = self._button_margin
        total_w = self._button_count * scaled_bw + (self._button_count - 1) * margin
        start_x = (width - total_w) / 2 + scaled_bw / 2
        y = height * self._button_center_y_ratio

        # Apply to existing buttons and labels
        for i, b in enumerate(self.buttons):
            cx = start_x + i * (scaled_bw + margin)
            b.center_x = cx
            b.center_y = y
            if b.sprite:
                b.sprite.center_x = cx
                b.sprite.center_y = y
                b.sprite.scale = btn_scale
            if b.label1 and b.label2:
                label_x = cx - 60
                b.label1.x = label_x
                b.label1.y = y - (scaled_bh / 2) - 24
                b.label2.x = label_x
                b.label2.y = y - (scaled_bh / 2) - 40

    @staticmethod
    def _next_state(s: ButtonState) -> ButtonState:
        if s == "normal":
            return "success"
        if s == "success":
            return "fail"
        return "normal"

    # ---- autoplay logic ----
    def on_update(self, delta_time: float):
        # advance time for timers
        self._elapsed += delta_time
        # Auto-revert buttons to normal after 1s without click/state change
        for b in self.buttons:
            if b.state != "normal" and (self._elapsed - b.last_changed) > 1.0:
                b.state = "normal"
                self._apply_state_texture(b)
        if not self.autoplay_enabled or self.controller is None:
            # still update particles decay even if autoplay off
            self._update_particles(delta_time)
            return
        # Accumulate time for interval pacing
        self._accum_time += delta_time
        if self._accum_time < self.autoplay_interval_sec:
            self._update_particles(delta_time)
            return
        self._accum_time = 0.0

        # Epsilon-greedy arm selection (using EMA as value estimate)
        arm = self._choose_arm()
        success, r = self.controller.pull(arm)
        self._last_reward = r
        self.episode_reward += r
        # Update sprite state for that arm
        b = self.buttons[arm]
        b.state = "success" if success else "fail"
        self._apply_state_texture(b)
        b.last_changed = self._elapsed
        # Rings represent the action (click); keep them yellow
        self._spawn_particles(b.center_x, b.center_y, arcade.color.YELLOW)

        # Step counters
        self.step_in_episode += 1
        if self.step_in_episode >= self.autoplay_episode_length:
            # New episode
            # Update best episode before resetting
            if self.episode_reward > self.best_episode_reward:
                self.best_episode_reward = self.episode_reward
                self.best_episode_number = self.episode
            self.episode += 1
            self.step_in_episode = 0
            self.episode_reward = 0.0
            self.reset_all()
        # Logging
        if self._logger is not None:
            self._logger.log_step(self.episode, self.step_in_episode, arm, success, r, self.policy, self.autoplay_epsilon)
        # Update particles after actions
        self._update_particles(delta_time)

    def _choose_arm_epsilon_greedy(self) -> int:
        import numpy as _np
        metrics = self.controller.get_metrics()
        K = len(metrics.counts)
        if _np.random.random() < self.autoplay_epsilon:
            return int(_np.random.randint(0, K))
        # Exploit: choose max EMA; fallback to means if EMA tied all zeros
        values = _np.array(metrics.ema_means, dtype=float)
        if values.max() <= 0 and any(c > 0 for c in metrics.counts):
            values = _np.array(metrics.means, dtype=float)
        return int(values.argmax())

    def _choose_arm_ucb1(self) -> int:
        import numpy as _np
        metrics = self.controller.get_metrics()
        n = max(1, self.controller.total_steps())
        means = _np.array(metrics.means, dtype=float)
        counts = _np.array(metrics.counts, dtype=float)
        # Encourage untried arms heavily
        bonus = _np.sqrt(2.0 * _np.log(max(2, n)) / _np.maximum(1.0, counts)) * self.ucb_c
        scores = means + bonus
        return int(scores.argmax())

    def _choose_arm_thompson(self) -> int:
        import numpy as _np
        succ = self.controller.successes() + 1.0
        fail = self.controller.failures() + 1.0
        samples = _np.random.beta(succ, fail)
        return int(samples.argmax())

    def _choose_arm(self) -> int:
        if self.policy == "ucb1":
            return self._choose_arm_ucb1()
        if self.policy == "thompson":
            return self._choose_arm_thompson()
        return self._choose_arm_epsilon_greedy()

    def _spawn_particles(self, x: float, y: float, color: tuple[int, int, int] = arcade.color.YELLOW):
        self._particles.append({"x": x, "y": y, "ttl": 0.35, "ttl_max": 0.35, "r": 10, "color": color})

    def _update_particles(self, dt: float):
        for p in list(self._particles):
            p["ttl"] -= dt
            p["r"] += 40 * dt
            if p["ttl"] <= 0:
                self._particles.remove(p)



def run_demo():
    window = LightChaserWindow()
    arcade.run()


