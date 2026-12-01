"""The SDLPoP engine as a subprocess: send one button mask per tick, get the frame and the full game state back."""
from __future__ import annotations

import os
import queue
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SDLPOP_DIR = Path(__file__).resolve().parent.parent / "SDLPoP"

BUTTONS = ("left", "right", "up", "down", "shift")
SCREEN_SHAPE = (200, 320, 3)
FRAME_STATE_KEYS = ("level", "room", "x", "y", "direction", "hp", "animation_frame", "sword")
GAME_ENDS = ("death", "level_complete", "time_expired", "victory")


def pressed(mask):
    return [name for bit, name in enumerate(BUTTONS) if mask >> bit & 1]


def button_mask(names):
    mask = 0
    for name in names:
        mask |= 1 << BUTTONS.index(name)
    # The game's keyboard handler gives left and up priority over their opposites.
    if mask & 1:
        mask &= ~2
    if mask & 4:
        mask &= ~8
    return mask


@dataclass(frozen=True)
class Frame:
    index: int
    mask: int
    dt_ticks: int
    next_ticks: int
    end: str
    state: tuple[int, ...]
    rgb: np.ndarray


def read_frames(pipe, messages):
    """Each frame is a text header line followed by the raw RGB screen."""
    try:
        while True:
            line = pipe.readline(256)
            if not line:
                raise EOFError("the engine closed its output")
            fields = line.decode("ascii").split()
            if len(fields) != 6 + len(FRAME_STATE_KEYS) or fields[0] != "POP1":
                raise ValueError(f"unexpected frame header: {line!r}")
            index, mask, dt_ticks, next_ticks = map(int, fields[1:5])
            end = fields[5]
            state = tuple(map(int, fields[6:]))
            payload = pipe.read(int(np.prod(SCREEN_SHAPE)))
            if len(payload) != np.prod(SCREEN_SHAPE):
                raise EOFError("incomplete frame")
            rgb = np.frombuffer(payload, np.uint8).reshape(SCREEN_SHAPE)
            messages.put(Frame(index, mask, dt_ticks, next_ticks, end, state, rgb))
            if end != "playing":
                return
    except (OSError, ValueError, EOFError) as error:
        messages.put(error)


class Game:
    """The engine process. It writes every tick's frame to stdout and its full state to a log file."""

    def __init__(self, level=1, seed=1):
        self.log_dir = tempfile.TemporaryDirectory()
        log_path = Path(self.log_dir.name) / "state.bin"
        environment = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                           SDL_RENDER_DRIVER="software", POP_STATE_LOG=str(log_path))
        self.process = subprocess.Popen(
            [str(SDLPOP_DIR / "prince"), "--recorder", str(level), f"seed={seed}", "mute"],
            cwd=SDLPOP_DIR, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.messages = queue.Queue()
        self.reader = threading.Thread(target=read_frames, args=(self.process.stdout, self.messages), daemon=True)
        self.reader.start()
        self.frame = self.receive(index=0, mask=0)
        if self.frame.state[0] != level or self.frame.end != "playing":
            self.close()
            raise RuntimeError("the engine did not start the requested level")
        self.log = StateLog(log_path)
        self.fields = self.log.newest()

    @property
    def rgb(self):
        return self.frame.rgb

    def receive(self, index, mask):
        try:
            result = self.messages.get(timeout=15)
        except queue.Empty as error:
            raise RuntimeError("the engine did not answer within 15 s") from error
        if isinstance(result, Exception):
            raise RuntimeError(f"reading the engine output failed: {result}") from result
        in_sync = result.index == index and result.mask == mask
        if index > 0:
            in_sync = in_sync and result.dt_ticks == self.frame.next_ticks
        if not in_sync:
            raise RuntimeError("lost sync between the buttons sent and the frames received")
        return result

    def step(self, mask):
        if self.frame.end != "playing":
            raise RuntimeError("the game has ended")
        mask = button_mask(pressed(mask))
        self.process.stdin.write(bytes([mask]))
        self.process.stdin.flush()
        self.frame = self.receive(self.frame.index + 1, mask)
        self.fields = self.log.newest()
        return self.frame

    def close(self):
        if self.process is None:
            return
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.reader.join(timeout=2)
        finally:
            self.process.stdout.close()
            self.process = None
            if hasattr(self, "log"):
                self.log.close()
            self.log_dir.cleanup()


class StateLog:
    """The engine's state log: a header of "name size" lines ending in "END", then one fixed-size record per tick."""

    def __init__(self, path):
        self.file = open(path, "rb")
        head = b""
        while b"END\n" not in head:
            head += self.file.read(4096)
        end = head.index(b"END\n") + 4
        self.layout = []
        offset = 0
        for line in head[:end].decode().splitlines()[:-1]:
            name, size = line.split()
            self.layout.append((name, offset, int(size)))
            offset += int(size)
        self.record_size = offset
        self.buffer = head[end:]

    def newest(self, timeout=10.0):
        """Fields of the newest complete record; older records are dropped."""
        deadline = time.monotonic() + timeout
        while len(self.buffer) < self.record_size:
            chunk = self.file.read(self.record_size)
            if not chunk and time.monotonic() > deadline:
                raise RuntimeError(f"no state record from the engine after {timeout} s")
            self.buffer += chunk
        n = len(self.buffer) // self.record_size
        record = np.frombuffer(self.buffer[(n - 1) * self.record_size: n * self.record_size], np.uint8)
        self.buffer = self.buffer[n * self.record_size:]
        return decode_record(record, self.layout)

    def close(self):
        self.file.close()


CHAR_LAYOUT = [("frame", 0, "u1"), ("x", 1, "u1"), ("y", 2, "u1"), ("direction", 3, "i1"), ("curr_col", 4, "i1"),
               ("curr_row", 5, "i1"), ("action", 6, "u1"), ("fall_x", 7, "i1"), ("fall_y", 8, "i1"),
               ("room", 9, "u1"), ("repeat", 10, "u1"), ("charid", 11, "u1"), ("sword", 12, "u1"),
               ("alive", 13, "i1"), ("curr_seq", 14, "<u2")]
MOB_LAYOUT = [("xh", 0, "u1"), ("y", 1, "u1"), ("room", 2, "u1"), ("speed", 3, "i1"), ("type", 4, "u1"),
              ("row", 5, "u1")]
TROB_LAYOUT = [("tilepos", 0, "u1"), ("room", 1, "u1"), ("type", 2, "i1")]
CHAR_STRUCTS = ("Kid", "Guard", "Char", "Opp")
SIGNED_FIELDS = {
    "control_x", "control_y", "control_shift", "control_forward", "control_backward", "control_up", "control_down",
    "control_shift2", "ctrl1_forward", "ctrl1_backward", "ctrl1_up", "ctrl1_down", "ctrl1_shift2", "super_jump_col",
    "super_jump_row", "infrontx", "collision_row", "prev_collision_row", "rem_min", "hitp_delta", "guardhp_delta",
    "roomleave_result", "knock", "char_col_left", "char_col_right", "char_top_row", "char_bottom_row",
    "prev_char_top_row", "prev_char_col_left", "prev_char_col_right", "curr_room", "guard_notice_timer",
    "can_guard_see_kid", "united_with_shadow", "mobs_count", "trobs_count", "demo_time", "jumped_through_mirror",
    "pickup_obj_type", "kid_sword_strike", "is_guard_notice"}
SIGNED_ARRAYS = {"curr_row_coll_room", "below_row_coll_room", "above_row_coll_room", "prev_coll_room"}


def read_value(record, offset, dtype):
    size = np.dtype(dtype).itemsize
    return int(record[offset: offset + size].copy().view(dtype)[0])


def decode_record(record, layout):
    """One raw record -> {field name: int}. Arrays are expanded as name[i], the level's tiles as fg[room,tile]."""
    fields = {}
    for name, offset, size in layout:
        if name == "level":
            for i in range(720):
                fields[f"fg[{i // 30 + 1},{i % 30}]"] = int(record[offset + i])
                fields[f"bg[{i // 30 + 1},{i % 30}]"] = int(record[offset + 720 + i])
            for i in range(1440, size):
                fields[f"level_raw[{i}]"] = int(record[offset + i])
        elif name in CHAR_STRUCTS:
            for field, field_offset, dtype in CHAR_LAYOUT:
                fields[f"{name}.{field}"] = read_value(record, offset + field_offset, dtype)
        elif name == "mobs":
            for j in range(size // 6):
                for field, field_offset, dtype in MOB_LAYOUT:
                    fields[f"mobs[{j}].{field}"] = read_value(record, offset + 6 * j + field_offset, dtype)
        elif name == "trobs":
            for j in range(size // 3):
                for field, field_offset, dtype in TROB_LAYOUT:
                    fields[f"trobs[{j}].{field}"] = read_value(record, offset + 3 * j + field_offset, dtype)
        elif name == "torch_colors" or name in SIGNED_ARRAYS or (size == 10 and "coll" in name):
            dtype = "i1" if name in SIGNED_ARRAYS else "u1"
            for i in range(size):
                fields[f"{name}[{i}]"] = read_value(record, offset + i, dtype)
        else:
            signed = name in SIGNED_FIELDS
            dtype = {1: "i1" if signed else "u1", 2: "<i2" if signed else "<u2", 4: "<u4"}[size]
            fields[name] = read_value(record, offset, dtype)
    return fields
