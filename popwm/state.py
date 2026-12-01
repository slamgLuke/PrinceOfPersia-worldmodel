"""The world state the dynamics model advances, for a batch of N games.

    kid           (N, len(kid_columns))  the kid's fields, named by the dynamics checkpoint's kid_columns
    room          (N,)                   the kid's room
    fg, bg        (N, 24, 30) uint8      every tile byte of the level (type + flags, modifier)
    trob          (N, 24, 30) int8       the animation each tile is running (TROB_NONE without one)
    mobs          (N, n_mob, 7)          falling loose floors: present, xh, y, room, speed, type, row
    mob_source    (N, n_mob, 3)          the cell each falling piece came from
    mob_offset    (N, n_mob, 2)          how far it has fallen from there: (dy, rows)
    plate_timer   (N, n_plates)          the doorlink timer of every plate of the level
    coll          (N, 8, 10)             the engine's collision memory (collision.COLL_ARRAYS)
    coll_rows     (N, 3)                 edge_type, collision_row, prev_collision_row
    guard         (N, 15)                the guard, guard.CHAR_FIELDS
    guard_state   (N, 8)                 GUARD_STATE
    guard_slots   N x GuardSlots         the level's per-room guards
"""
from __future__ import annotations

import numpy as np

from popwm.collision import COLL_ARRAYS
from popwm.guard import CHAR_FIELDS, DIR_NONE, GuardSlots
from popwm.level import (DOORLINKS2_OFFSET, GUARDS_OFFSET, N_ROOMS, NOT_APPLICABLE, ROOM_COLS, ROOM_ROWS,
                         TILE_LOOSE_FLOOR, TILES_PER_ROOM, Level)

GUARD_STATE = ["guardhp_curr", "guardhp_max", "guard_refrac", "justblocked", "droppedout", "guard_skill",
               "curr_guard_color", "can_guard_see_kid"]
MOB_FIELDS = ["xh", "y", "room", "speed", "type", "row"]
MOB_PRESENT, MOB_XH, MOB_Y, MOB_ROOM, MOB_SPEED, MOB_TYPE, MOB_ROW = range(7)

TROB_NONE = -9
# The engine marks a finishing trob with type -1, which would collide with NOT_APPLICABLE.
TROB_ENDING = -2

# A falling piece's spawn height in each row (seg007.c y_loose_land), indexed by row + 1.
Y_LOOSE_LAND = (2, 65, 128, 191, 254)
# A piece's y drops by this much when it falls into the room below (seg007.c mob_down_a_row).
Y_PER_ROOM = 192


class State:
    ARRAYS = ("kid", "room", "fg", "bg", "trob", "mobs", "plate_timer", "mob_source", "mob_offset", "coll",
              "coll_rows", "guard", "guard_state")

    def __init__(self, kid, room, fg, bg, trob, mobs, plate_timer, mob_source, mob_offset, coll, coll_rows, guard,
                 guard_state, guard_slots):
        self.kid = np.asarray(kid, np.int64)
        self.room = np.asarray(room, np.int64)
        self.fg = np.asarray(fg, np.uint8)
        self.bg = np.asarray(bg, np.uint8)
        self.trob = np.asarray(trob, np.int8)
        self.mobs = np.asarray(mobs, np.int64)
        self.plate_timer = np.asarray(plate_timer, np.int64)
        self.mob_source = np.asarray(mob_source, np.int64)
        self.mob_offset = np.asarray(mob_offset, np.int64)
        self.coll = np.asarray(coll, np.int64)
        self.coll_rows = np.asarray(coll_rows, np.int64)
        self.guard = np.asarray(guard, np.int64)
        self.guard_state = np.asarray(guard_state, np.int64)
        self.guard_slots = list(guard_slots)

    def __len__(self):
        return len(self.kid)

    def copy(self):
        arrays = [getattr(self, name).copy() for name in self.ARRAYS]
        return State(*arrays, [slots.copy() for slots in self.guard_slots])

    def guard_char(self, i):
        return {field: int(self.guard[i, k]) for k, field in enumerate(CHAR_FIELDS)}

    def set_guard_char(self, i, char):
        for k, field in enumerate(CHAR_FIELDS):
            self.guard[i, k] = int(char[field])

    def guard_value(self, i, name):
        return int(self.guard_state[i, GUARD_STATE.index(name)])

    def set_guard_value(self, i, name, value):
        self.guard_state[i, GUARD_STATE.index(name)] = int(value)

    def guard_active(self):
        """(N,) bool: a guard is in the kid's room."""
        room = self.guard[:, CHAR_FIELDS.index("room")]
        direction = self.guard[:, CHAR_FIELDS.index("direction")]
        return (direction != DIR_NONE) & (room == self.room) & (room > 0)


def state_from_engine(fields, level: Level, kid_columns):
    """A one-row State from one tick of the engine's state log (engine.decode_record)."""
    kid = []
    for name in kid_columns:
        # control_* holds the guard's buttons while a guard is in the room; ctrl1_* is always the kid's.
        if name.startswith("control_"):
            name = name.replace("control_", "ctrl1_")
        kid.append(fields[name])

    fg = np.zeros((N_ROOMS, TILES_PER_ROOM), np.uint8)
    bg = np.zeros((N_ROOMS, TILES_PER_ROOM), np.uint8)
    for room in range(1, N_ROOMS + 1):
        for tile in range(TILES_PER_ROOM):
            fg[room - 1, tile] = fields[f"fg[{room},{tile}]"]
            bg[room - 1, tile] = fields[f"bg[{room},{tile}]"]

    trob = np.full((N_ROOMS, TILES_PER_ROOM), TROB_NONE, np.int8)
    for j in range(fields["trobs_count"]):
        engine_type = fields[f"trobs[{j}].type"]
        trob[fields[f"trobs[{j}].room"] - 1, fields[f"trobs[{j}].tilepos"]] = (
            TROB_ENDING if engine_type == -1 else engine_type)

    mobs, mob_source, mob_offset = read_mobs(fields, level)

    plate_timer = []
    for room, row, col in level.plate_cells:
        doorlink = int(bg[room - 1, row * ROOM_COLS + col])
        plate_timer.append(fields[f"level_raw[{DOORLINKS2_OFFSET + doorlink}]"] & 0x1F)

    coll = [[fields[f"{name}[{c}]"] for c in range(10)] for name in COLL_ARRAYS]
    coll_rows = [fields["edge_type"], fields["collision_row"], fields["prev_collision_row"]]
    guard = [fields[f"Guard.{field}"] for field in CHAR_FIELDS]
    guard_state = [fields[name] for name in GUARD_STATE]
    guard_bytes = [fields[f"level_raw[{GUARDS_OFFSET + j}]"] for j in range(GuardSlots.SIZE)]

    return State([kid], [fields["Kid.room"]], [fg], [bg], [trob], [mobs], [plate_timer], [mob_source],
                  [mob_offset], [coll], [coll_rows], [guard], [guard_state], [GuardSlots.from_bytes(guard_bytes)])


def read_mobs(fields, level: Level):
    """The engine's falling pieces in slots, with the loose floor each one came from and how far it has fallen."""
    n_slots = level.n_mob_slots
    mobs = np.full((n_slots, 1 + len(MOB_FIELDS)), NOT_APPLICABLE, np.int64)
    mobs[:, MOB_PRESENT] = 0
    source = np.full((n_slots, 3), -1, np.int64)
    offset = np.full((n_slots, 2), NOT_APPLICABLE, np.int64)
    count = fields["mobs_count"]
    if count > n_slots:
        raise RuntimeError(f"more than {n_slots} falling pieces")
    for m in range(count):
        mob = {field: fields[f"mobs[{m}].{field}"] for field in MOB_FIELDS}
        mobs[m] = [1] + [mob[field] for field in MOB_FIELDS]
        room, row, col = mob["room"], mob["row"], mob["xh"] // 4
        rooms_crossed = 0
        if mob["y"] != Y_LOOSE_LAND[row + 1]:
            room, row, col, rooms_crossed = loose_floor_above(level, room, row, col)
        source[m] = (room, row, col)
        offset[m] = (mob["y"] + Y_PER_ROOM * rooms_crossed - Y_LOOSE_LAND[row + 1],
                     mob["row"] + ROOM_ROWS * rooms_crossed - row)
    return mobs, source, offset


def loose_floor_above(level: Level, room, row, col):
    """The loose floor a piece already falling at (room, row, col) came from, and how many rooms it has crossed."""
    rooms_crossed = 0
    while level.type0(room, row, col) != TILE_LOOSE_FLOOR:
        row -= 1
        if row < 0:
            room = int(level.roomlinks[room - 1][2])
            row = ROOM_ROWS - 1
            rooms_crossed += 1
            if room == 0:
                raise RuntimeError("a falling piece has no loose floor above it")
    return room, row, col, rooms_crossed
