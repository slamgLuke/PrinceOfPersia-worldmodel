"""Play Prince of Persia inside the learned world model.

    python play.py
    python play.py --tilefix --compare

The real game provides the starting state. From then on, every frame on the left is the dynamics model advancing
the state from your keys and the renderer drawing it. With --compare the real game runs next to it with the same
keys.

Keys: arrows or WASD to move, Shift for shift. 12 steps per second, like the game.
    R    restart                    P    pause / resume
    Y    copy the real game's state into the model (with --compare)
    N    single step while paused   F12  screenshot
    Esc  quit
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from popwm.dynamics import load_dynamics
from popwm.engine import Game, pressed
from popwm.features import WindowOutsideArea
from popwm.renderer import load_renderer
from popwm.state import state_from_engine

ROOT = Path(__file__).resolve().parent
STEP_SECONDS = 5 / 60
KEYS = {"left": ("K_LEFT", "K_a"), "right": ("K_RIGHT", "K_d"), "up": ("K_UP", "K_w"), "down": ("K_DOWN", "K_s"),
        "shift": ("K_LSHIFT", "K_RSHIFT")}
BUTTON_BITS = {"left": 0, "right": 1, "up": 2, "down": 3, "shift": 4}


class RealGame:
    def __init__(self, start, seed, dynamics):
        level, seed = (start["level"], start["seed"]) if start else (1, seed)
        self.game = Game(level, seed)
        for mask in (start["actions"] if start else []):
            self.game.step(mask)
        self.dynamics = dynamics

    @property
    def rgb(self):
        return self.game.rgb

    @property
    def room(self):
        return int(self.game.frame.state[1])

    def state(self):
        return state_from_engine(self.game.fields, self.dynamics.level, self.dynamics.kid_columns)

    def step(self, mask):
        return self.game.step(mask)

    def close(self):
        self.game.close()


class Dream:
    """The world model's game: a State that the dynamics model advances and the renderer draws."""

    def __init__(self, dynamics, renderer, state, seed):
        self.dynamics = dynamics
        self.renderer = renderer
        self.state = state.copy()
        self.torch_rng = np.random.default_rng(seed)
        self.guard_rng = np.random.default_rng(seed)
        self.stopped = ""

    def step(self, mask):
        if self.stopped == "":
            before = self.state
            try:
                self.state = self.dynamics.step(self.state, np.array([mask]), self.torch_rng, self.guard_rng)
            except WindowOutsideArea:
                self.stopped = "the kid left the area the model can see - R restart, Y resync"
            if self.stopped == "" and self.dynamics.dead(self.state)[0]:
                self.stopped = "the kid died - R restart"
            if self.stopped == "" and self.dynamics.level_complete(before, self.state)[0]:
                self.stopped = "LEVEL COMPLETE - R restart"
        return self.image()

    def image(self):
        return self.renderer.render(self.state, self.dynamics.kid_columns)[0]

    @property
    def room(self):
        return int(self.state.room[0])

    def differences(self, real_state):
        names = [name for k, name in enumerate(self.dynamics.kid_columns)
                 if self.state.kid[0, k] != real_state.kid[0, k]]
        if self.state.room[0] != real_state.room[0]:
            names.append("room")
        return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dynamics", type=Path, default=ROOT / "models" / "dynamics.pt")
    parser.add_argument("--renderer", type=Path, default=ROOT / "models" / "renderer.pt")
    parser.add_argument("--start", type=Path, help="start position: a JSON file with level, seed and actions")
    parser.add_argument("--compare", action="store_true", help="run the real game next to the model")
    parser.add_argument("--tilefix", action="store_true",
                        help="stop falling pieces from going back up and fallen loose floors from coming back")
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="quit after this many steps")
    args = parser.parse_args()

    import pygame as pg

    dynamics = load_dynamics(args.dynamics)
    dynamics.tilefix = args.tilefix
    renderer = load_renderer(args.renderer)
    start = json.loads(args.start.read_text()) if args.start else None

    pg.init()
    width, height = 320 * args.scale, 200 * args.scale
    status_height = 28
    gap = 8 if args.compare else 0
    screen = pg.display.set_mode((width * (2 if args.compare else 1) + gap, height + status_height))
    pg.display.set_caption("Prince of Persia world model" + (" + tilefix" if args.tilefix else ""))
    font = pg.font.Font(None, 22)
    keymap = {getattr(pg, key): BUTTON_BITS[button] for button, keys in KEYS.items() for key in keys}

    def reset():
        real = RealGame(start, args.seed, dynamics)
        dream = Dream(dynamics, renderer, real.state(), args.seed)
        if not args.compare:
            real.close()
            real = None
        return real, dream, dream.image()

    def draw(image, x):
        surface = pg.image.frombuffer(np.ascontiguousarray(image).tobytes(), (320, 200), "RGB")
        screen.blit(pg.transform.scale(surface, (width, height)), (x, 0))

    real, dream, shown = reset()
    real_image = real.rgb if real else None
    real_note = ""
    paused, steps, step_ms = False, 0, 0.0
    next_time = time.monotonic()
    running = True
    while running:
        single_step = False
        for event in pg.event.get():
            if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                running = False
            elif event.type == pg.KEYDOWN:
                if event.key == pg.K_r:
                    if real:
                        real.close()
                    real, dream, shown = reset()
                    real_image, real_note, steps = (real.rgb if real else None), "", 0
                elif event.key == pg.K_p:
                    paused = not paused
                elif event.key == pg.K_n:
                    single_step = True
                elif event.key == pg.K_y and real:
                    dream = Dream(dynamics, renderer, real.state(), args.seed)
                    shown = dream.image()
                elif event.key == pg.K_F12:
                    folder = ROOT / "screenshots"
                    folder.mkdir(exist_ok=True)
                    pg.image.save(screen, str(folder / f"{time.strftime('%Y%m%d-%H%M%S')}.png"))

        held = pg.key.get_pressed()
        mask = 0
        for key, bit in keymap.items():
            if held[key]:
                mask |= 1 << bit
        if mask & 3 == 3:
            mask &= ~3
        if mask & 12 == 12:
            mask &= ~12

        now = time.monotonic()
        if (not paused and now >= next_time) or single_step:
            started = time.perf_counter()
            shown = dream.step(mask)
            step_ms = 0.9 * step_ms + 0.1 * (time.perf_counter() - started) * 1000
            if real and real_note == "":
                frame = real.step(mask)
                real_image = frame.rgb
                if frame.end != "playing":
                    real_note = f"real game ended: {frame.end}"
            steps += 1
            next_time = max(next_time + STEP_SECONDS, now - STEP_SECONDS)
            if args.max_steps and steps >= args.max_steps:
                running = False

        screen.fill((0, 0, 0))
        draw(shown, 0)
        if real_image is not None:
            draw(real_image, width + gap)
        if dream.stopped:
            state_note = f"  {dream.stopped}"
        elif real and real_note == "":
            different = dream.differences(real.state())
            state_note = f"  state differs: {','.join(different)[:60]}" if different else "  state = real"
        else:
            state_note = ""
        room_note = f"ROOM {dream.room}"
        if real and real_note == "" and real.room != dream.room:
            room_note += f" (real: {real.room})"
        keys = "+".join(pressed(mask)) or "-"
        status = (f"{room_note}  MODEL{' | REAL' if args.compare else ''}  step {steps}  keys {keys:<20s} "
                  f"{step_ms:4.0f} ms{'  PAUSED (P resume, N step)' if paused else ''}  {real_note}{state_note}")
        screen.blit(font.render(status, True, (230, 230, 230)), (6, height + 5))
        pg.display.flip()
        time.sleep(0.002)

    if real:
        real.close()
    pg.quit()


if __name__ == "__main__":
    main()
