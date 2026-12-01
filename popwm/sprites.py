"""The kid's animation frames and where they put him on the tile grid, computed like the engine does.

Kid.x is in engine x units (a room is 140 wide, 14 per tile, starting at x = 58), Kid.y in screen pixels.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image

from popwm.engine import SDLPOP_DIR
from popwm.level import ROOM_WIDTH_X

SCREEN_H, SCREEN_W = 200, 320
SCREEN_LEFT_X = 58
TILE_W = 14
TILE_H = 63
# The y of each row's floor, indexed by row + 1 (row -1 is the bottom row of the room above).
Y_LAND = np.array([-8, 55, 118, 181, 244])

NO_IMAGE = 255
FRAME_WEIGHT_X = 0x1F
FRAME_THIN = 0x20
# Image k of the kid's sprite sheet is res(401 + k).png.
FIRST_KID_SPRITE = 401


def c_array(source, name):
    """The values of the C array initializer that starts with `name`."""
    body = source[source.index(name):]
    body = body[body.index("{") + 1: body.index("};")]
    return [int(v, 0) for v in re.findall(r"-?0x[0-9A-Fa-f]+|-?\d+", body)]


def signed_byte(values):
    return np.where(values > 127, values - 256, values)


class FrameTable:
    """frame_table_kid from the engine source (seg006.c) and the size of every frame's sprite."""

    def __init__(self):
        source = (SDLPOP_DIR / "src" / "seg006.c").read_text()
        body = source[source.index("frame_table_kid[] = {"):]
        body = body[body.index("{") + 1: body.index("\n};")]
        rows = re.findall(r"\{([^{}]*)\}", body)
        table = np.array([[int(eval(value)) for value in row.split(",")] for row in rows], np.int64)
        self.image = table[:, 0]
        self.sword = table[:, 1]
        self.dx = signed_byte(table[:, 2])
        self.dy = signed_byte(table[:, 3])
        self.flags = table[:, 4]
        self.width = np.zeros(len(table), np.int64)
        self.height = np.zeros(len(table), np.int64)
        for frame, image in enumerate(self.image):
            # A sword bit in the upper bits means the frame is drawn from another sprite sheet.
            if image == NO_IMAGE or self.sword[frame] >> 6 != 0:
                continue
            width, height = Image.open(SDLPOP_DIR / "data" / "KID" / f"res{FIRST_KID_SPRITE + int(image)}.png").size
            self.width[frame] = width
            self.height[frame] = height


FRAMES = FrameTable()


def y_to_row(y):
    """The tile row that contains y (-1 is the room above)."""
    return (np.asarray(y) + 60) // TILE_H % 4 - 1


def height_above_floor(y, row):
    return y - Y_LAND[np.clip(row + 1, 0, 4)]


def kid_weight_column(x, frame, direction):
    """The tile column of the kid's weight point, and his offset inside it (0..13)."""
    frame = np.clip(frame, 0, len(FRAMES.dx) - 1)
    weight_dx = FRAMES.dx[frame] - (FRAMES.flags[frame] & FRAME_WEIGHT_X)
    weight_x = x + np.where(direction < 0, -weight_dx, weight_dx)
    # The engine shifts by half a tile before dividing into columns.
    col, xoff = np.divmod(weight_x - TILE_W // 2 - SCREEN_LEFT_X, TILE_W)
    return col, xoff


def screen_x(x):
    return (np.asarray(x).astype(np.float32) - SCREEN_LEFT_X) * SCREEN_W / ROOM_WIDTH_X
