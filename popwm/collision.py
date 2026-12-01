"""The engine's collision memory (seg004.c), computed rather than learned.

For the kid's collision row and the rows above and below it, the engine keeps a room byte and a wall-flags byte per
room column, plus a copy of the previous tick's. It is a function of the kid's collision box after his move, the
wall types of the tiles around him and the previous memory. This build does not define FIX_COLL_FLAGS, so flags of
columns that are not checked again stay in the arrays.
"""
from __future__ import annotations

import numpy as np

from popwm.engine import SDLPOP_DIR
from popwm.level import ROOM_COLS, TILE_TYPE_MASK, TILE_WALL, find_room_of_tile
from popwm.sprites import FRAME_THIN, FRAMES, SCREEN_LEFT_X, TILE_H, TILE_W, c_array

COLL_ARRAYS = ["curr_row_coll_room", "curr_row_coll_flags", "below_row_coll_room", "below_row_coll_flags",
               "above_row_coll_room", "above_row_coll_flags", "prev_coll_room", "prev_coll_flags"]
# (row name, index of its rooms in COLL_ARRAYS, index of its flags)
MEMORY_ROWS = [("curr", 0, 1), ("below", 2, 3), ("above", 4, 5), ("prev", 6, 7)]

TILE_MIDX = 7
TILE_RIGHTX = 13
FIRST_ONSCREEN_COLUMN = 5
X_BUMP = (-12, 2, 16, 30, 44, 58, 72, 86, 100, 114, 128, 142, 156, 170, 184, 198, 212, 226, 240, 254)
WALL_DIST_FROM_LEFT = (0, 10, 0, -1, 0, 0)
WALL_DIST_FROM_RIGHT = (0, 0, 10, 13, 0, 0)
ACTION_TURN = 7


def read_tile_division_tables():
    """get_tile_div_mod's lookup tables (seg006.c), including the bytes the DOS version reads past their ends."""
    source = (SDLPOP_DIR / "src" / "seg006.c").read_text()
    mod_table = c_array(source, "tile_mod_tbl[256] = {")
    function = source[source.index("int get_tile_div_mod(int xpos) {"):]
    bytes_before = c_array(function, "static const byte bogus[] = {")
    bytes_after = c_array(function[function.index("xpos >= tblSize"):], "static const byte bogus[] = {")
    return mod_table, bytes_before, bytes_after


TILE_MOD_TABLE, BYTES_BEFORE_TABLES, BYTES_AFTER_TABLES = read_tile_division_tables()


def tile_div_mod(xpos):
    """get_tile_div_mod: the tile column of an engine x position, with the DOS overflow reads for x < 0 and
    x >= 256."""
    column = (xpos - SCREEN_LEFT_X) // TILE_W
    if xpos < 0:
        if len(BYTES_BEFORE_TABLES) + xpos < 0:
            raise ValueError(f"xpos {xpos} out of range")
        column = BYTES_BEFORE_TABLES[len(BYTES_BEFORE_TABLES) + xpos]
    if xpos >= 256:
        if xpos - 256 >= len(BYTES_AFTER_TABLES):
            raise ValueError(f"xpos {xpos} out of range")
        column = TILE_MOD_TABLE[xpos - 256]
    return column


def row_of_y(y):
    """The tile row of y without wrapping, so a kid already below the room's bottom gets row 3, not -1."""
    return (int(y) + 60) // TILE_H - 1


def c_div(a, b):
    """Integer division that rounds toward zero, like C."""
    quotient = abs(a) // abs(b)
    return quotient if (a >= 0) == (b > 0) else -quotient


def wall_type(tile_type):
    if tile_type in (4, 7, 12):
        return 1
    if tile_type == 13:
        return 2
    if tile_type == 18:
        return 3
    if tile_type == 20:
        return 4
    return 0


def get_tile(fg, roomlinks, room, col, row):
    """seg006.c get_tile: (tile type, room the tile is in (0 outside the level), its column)."""
    src_room, src_row, src_col = find_room_of_tile(roomlinks, room, row, col)
    if src_room == 0:
        return TILE_WALL, 0, src_col
    return int(fg[src_room - 1, src_row * ROOM_COLS + src_col]) & TILE_TYPE_MASK, src_room, src_col


class CollisionMemory:
    ROWS = ("curr", "below", "above", "prev")

    def __init__(self, rooms, flags, collision_row, prev_collision_row):
        self.rooms = {name: np.array(rooms[name], np.int64) for name in self.ROWS}
        self.flags = {name: np.array(flags[name], np.int64) for name in self.ROWS}
        self.collision_row = int(collision_row)
        self.prev_collision_row = int(prev_collision_row)

    @staticmethod
    def from_arrays(coll, coll_rows):
        rooms = {name: coll[r] for name, r, _ in MEMORY_ROWS}
        flags = {name: coll[f] for name, _, f in MEMORY_ROWS}
        return CollisionMemory(rooms, flags, coll_rows[1], coll_rows[2])

    def to_arrays(self, coll_out, coll_rows_out):
        for name, r, f in MEMORY_ROWS:
            coll_out[r] = self.rooms[name]
            coll_out[f] = self.flags[name]
        coll_rows_out[1] = self.collision_row
        coll_rows_out[2] = self.prev_collision_row

    def copy(self):
        return CollisionMemory(self.rooms, self.flags, self.collision_row, self.prev_collision_row)


def collision_box(x, direction, frame):
    """set_char_collision after load_frame_to_obj: the left and right x of the kid's collision box."""
    dx = int(FRAMES.dx[frame])
    facing_left = direction < 0
    obj_x = (((-dx if facing_left else dx) + x) << 1) - 116
    if ((int(FRAMES.flags[frame]) ^ (direction & 0xFF)) & 0x80) == 0:
        obj_x += 1
    half_width = (int(FRAMES.width[frame]) + 1) // 2
    left = c_div(obj_x, 2) + 58
    if not facing_left:
        left -= half_width
    right = left + half_width
    if int(FRAMES.flags[frame]) & FRAME_THIN:
        left += 4
        right -= 4
    return left, right


def row_collision_data(fg, roomlinks, room, row, left_col, right_col, left_coll, right_coll, rooms_out, flags_out):
    """seg004.c get_row_collision_data, writing at each tile's own column."""
    tile_left_x = X_BUMP[left_col + FIRST_ONSCREEN_COLUMN] + TILE_MIDX
    for column in range(left_col, right_col + 1):
        tile_type, src_room, src_col = get_tile(fg, roomlinks, room, column, row)
        kind = wall_type(tile_type)
        left_wall = WALL_DIST_FROM_LEFT[kind] + tile_left_x if kind else 0xFF
        right_wall = tile_left_x - WALL_DIST_FROM_RIGHT[kind] + TILE_RIGHTX if kind else 0
        value = 0x0F if left_wall < right_coll else 0
        if right_wall > left_coll:
            value |= 0xF0
        flags_out[src_col] = value
        rooms_out[src_col] = src_room
        tile_left_x += TILE_W


def next_memory(memory: CollisionMemory, fg, roomlinks, room, x, direction, frame, action, row):
    """check_collisions for the kid after his move. x and row are in the coordinates of `room`, the room he was in
    before exit_room."""
    new = memory.copy()
    if action == ACTION_TURN:
        return new
    new.collision_row = int(row)
    # move_coll_to_prev
    if new.collision_row in (memory.prev_collision_row, memory.prev_collision_row - 3,
                             memory.prev_collision_row + 3):
        source = "curr"
    elif new.collision_row in (memory.prev_collision_row - 1, memory.prev_collision_row + 2):
        source = "above"
    else:
        source = "below"
    new.rooms["prev"] = memory.rooms[source].copy()
    new.flags["prev"] = memory.flags[source].copy()
    for name in ("below", "above", "curr"):
        new.rooms[name] = np.full(10, -1, np.int64)
    new.prev_collision_row = new.collision_row

    left_coll, right_coll = collision_box(x, direction, frame)
    right_checked = min(tile_div_mod(right_coll - 7) + 2, 11)
    left_checked = tile_div_mod(left_coll - 7) - 1
    for name, checked_row in (("curr", new.collision_row), ("below", new.collision_row + 1),
                              ("above", new.collision_row - 1)):
        row_collision_data(fg, roomlinks, room, checked_row, left_checked, right_checked, left_coll, right_coll,
                           new.rooms[name], new.flags[name])
    return new
