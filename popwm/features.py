"""Raw inputs of the dynamics network's heads. Every value is an integer that the network embeds through a Vocab.

Nothing absolute about the room or the kid's place in it is an input: objects see the kid and the falling pieces as
offsets from themselves, and the kid sees the 15 tiles around him.
"""
from __future__ import annotations

import numpy as np

from popwm.collision import COLL_ARRAYS, TILE_MIDX
from popwm.guard import CHAR_FIELDS
from popwm.level import (NOT_APPLICABLE, ROOM_COLS, ROOM_OUTSIDE, TILE_GATE, TILE_LEVEL_DOOR, TILE_LOOSE_FLOOR,
                         TILE_TYPE_MASK, TILE_WALL, Level, find_room_of_tile, room_move_offset)
from popwm.sprites import SCREEN_LEFT_X, TILE_W, height_above_floor, kid_weight_column, y_to_row
from popwm.state import MOB_PRESENT, MOB_ROOM, MOB_ROW, MOB_SPEED, MOB_TYPE, MOB_XH, MOB_Y, TROB_NONE, Y_LOOSE_LAND

KID_INPUTS = ["kid_xoff", "kid_yoff_from_y", "Kid.direction", "Kid.frame", "Kid.curr_seq", "Kid.action",
              "Kid.fall_x", "Kid.fall_y", "Kid.repeat", "control_forward", "control_backward", "control_up",
              "control_down", "control_shift2", "need_level1_music"]

WINDOW_ROWS = [-1, 0, 1]
WINDOW_COLS = [-2, -1, 0, 1, 2]   # relative to the kid's column, in the direction he faces
WINDOW_MOD_TYPES = (TILE_GATE, TILE_LOOSE_FLOOR)   # the only window tiles whose modifier is an input
UNCHECKED = -1                    # a window cell the collision memory does not cover
NO_PIECE = -9
FAR = 99
KID_OFFSET_CLIP = 9
PIECE_OFFSET_CLIP = 3
MAX_LINKED_PLATES = 3
ABOVE_ROWS = 2
TOWARD_KID_ROWS = 3
LEVEL_DOOR_OPEN_MOD = 43

# Each tile slot is run by the network of the kind of its current tile type.
KIND_NAMES = ["gate", "plate", "loose", "spikes", "other", "item"]
KIND_OF_TYPE = {4: "gate", 16: "gate", 6: "plate", 15: "plate", 11: "loose", 2: "spikes", 10: "item", 22: "item"}
NO_KIND = -1
# What drives each kind in the engine, and so what its network reads besides the tile itself.
KIND_DRIVERS = {
    "gate": ("plates",),
    "plate": ("kid", "pieces"),
    "loose": ("kid", "pieces"),
    "spikes": ("kid", "pieces"),
    "other": ("pieces",),
    "item": ("kid", "pieces"),
}
KID_DRIVEN_KINDS = [name for name in KIND_NAMES if "kid" in KIND_DRIVERS[name]]
# check_spike_below reads the kid's x from before his move.
KID_X_BEFORE_KINDS = ["spikes"]
# The type output of an object is SAME_TYPE when the tile keeps its type.
SAME_TYPE = -50

OBJECT_OWN = ["type", "mod", "trob", "timer", "above_1", "above_2", "toward_kid_1", "toward_kid_2", "toward_kid_3",
              "left", "right"]
OBJECT_KID = ["frame", "action", "direction", "xoff", "yoff", "drow", "dcol", "inside_room_cols", "dx_before"]
PIECE_FIELDS = ["drow", "dcol", "present_now", "speed_now", "y_in_row_now", "present_next", "speed_next",
                "y_in_row_next"]
PLATE_FIELDS = ["type", "timer_next", "trob_next", "timer_now", "trob_now"]
CELL_FIELDS = ["type", "mod", "room", "trob", "piece_speed", "piece_y", "coll_now", "coll_prev"]
OBJ_TYPE, OBJ_MOD, OBJ_TROB, OBJ_TIMER = range(4)

COLL_ROOM_ARRAY = {-1: "above_row_coll_room", 0: "curr_row_coll_room", 1: "below_row_coll_room"}
COLL_FLAG_ARRAY = {-1: "above_row_coll_flags", 0: "curr_row_coll_flags", 1: "below_row_coll_flags"}

DIST_CLIP = (-40, 70)
FAR_BEHIND = -99
FAR_AHEAD = 99
OTHER_ROOM = 999
DROW_CLIP = 2
CONTROL_CLASSES = ["nothing", "forward", "down back", "strike", "down", "down forward", "backward"]
POLICY_FIELDS = ["guard_frame", "guard_action", "guard_sword", "guard_alive", "guard_charid", "refrac", "justblocked",
                 "droppedout", "skill", "notice", "can_see", "kid_sword_strike", "kid_dist", "kid_drow",
                 "kid_same_direction", "kid_frame", "kid_action", "kid_sword", "kid_alive"]
GUARD_IN_FIELDS = ["xoff", "yoff", "direction", "frame", "curr_seq", "action", "fall_x", "fall_y", "repeat", "sword",
                   "alive", "charid", "hp", "refrac", "justblocked", "droppedout", "skill",
                   "kid_dist", "kid_drow", "kid_same_direction", "kid_frame", "kid_action", "kid_sword", "kid_alive"]
GUARD_OUT_FIELDS = ["dx", "dy", "direction", "frame", "curr_seq", "action", "fall_x", "fall_y", "repeat", "sword",
                    "alive", "dcol", "drow", "hp", "refrac", "justblocked", "notice", "droppedout"]


def column(kid, kid_columns, name):
    return kid[:, kid_columns.index(name)]


def kid_input(kid, kid_columns, name):
    """A kid column, or one of the tile quantities derived from it like the engine derives them."""
    if name in kid_columns:
        return column(kid, kid_columns, name)
    x = column(kid, kid_columns, "Kid.x")
    y = column(kid, kid_columns, "Kid.y")
    if name == "kid_row_from_y":
        return y_to_row(y)
    if name == "kid_yoff_from_y":
        return height_above_floor(y, y_to_row(y))
    col, xoff = kid_weight_column(x, column(kid, kid_columns, "Kid.frame"), column(kid, kid_columns, "Kid.direction"))
    return {"kid_col_from_x": col, "kid_xoff": xoff}[name]


def kid_tile(kid, kid_columns):
    return kid_input(kid, kid_columns, "kid_col_from_x"), kid_input(kid, kid_columns, "kid_row_from_y")


def kind_index_of_types(types):
    types = np.asarray(types, np.int64)
    out = np.full(types.shape, KIND_NAMES.index("other"), np.int64)
    for tile_type, kind_name in KIND_OF_TYPE.items():
        out[types == tile_type] = KIND_NAMES.index(kind_name)
    return out


def sort_sets(a):
    """a (..., M, F): sort the M items of every set by their fields, so a set's encoding ignores slot order."""
    shape = a.shape
    n_items, n_fields = shape[-2], shape[-1]
    rows = a.reshape(-1, n_fields)
    group = np.repeat(np.arange(rows.shape[0] // n_items), n_items)
    order = np.lexsort([rows[:, f] for f in reversed(range(n_fields))] + [group])
    return rows[order].reshape(shape)


def y_in_row(mobs):
    """A falling piece's height relative to its row's spawn height."""
    row = np.clip(mobs[..., MOB_ROW] + 1, 0, 4)
    height = mobs[..., MOB_Y] - np.array(Y_LOOSE_LAND)[row]
    return np.where(mobs[..., MOB_PRESENT] == 1, height, NOT_APPLICABLE)


def piece_area_cells(level: Level, mobs, rooms):
    """Area cell (i, j) of every present falling piece, as seen from each row's room; -1 when absent or out of
    the area."""
    n, n_mob = mobs.shape[:2]
    out = np.full((n, n_mob, 2), -1, np.int64)
    for k in range(n):
        area_cell = level.area_cell_of(int(rooms[k]))
        for m in range(n_mob):
            if mobs[k, m, MOB_PRESENT] != 1 or mobs[k, m, MOB_ROOM] <= 0:
                continue
            cell = (int(mobs[k, m, MOB_ROOM]), int(mobs[k, m, MOB_ROW]), int(mobs[k, m, MOB_XH]) // 4)
            if cell in area_cell:
                out[k, m] = area_cell[cell]
    return out


class WindowOutsideArea(Exception):
    pass


def window_cells(level: Level, col, row, direction):
    """Area indices of the 15 cells around the kid, (N, 3, 5) rows and columns."""
    area = level.area
    front = np.where(np.asarray(direction) < 0, -1, 1)
    rows = np.zeros((len(col), len(WINDOW_ROWS), len(WINDOW_COLS)), np.int64)
    cols = np.zeros_like(rows)
    for a, dr in enumerate(WINDOW_ROWS):
        for b, dc in enumerate(WINDOW_COLS):
            rows[:, a, b] = np.asarray(row) + dr - area.row0
            cols[:, a, b] = np.asarray(col) + dc * front - area.col0
    inside = (rows >= 0) & (rows < area.n_rows) & (cols >= 0) & (cols < area.n_cols)
    if not inside.all():
        raise WindowOutsideArea("the kid is too far outside his room for the stored tile area")
    return rows, cols


def kid_guard_inputs(kid, kid_columns, kid_room, guard, active):
    """The guard at t relative to the kid at t; NOT_APPLICABLE without an active guard."""
    kid_row = y_to_row(column(kid, kid_columns, "Kid.y"))
    distance = opp_distance(column(kid, kid_columns, "Kid.x"), column(kid, kid_columns, "Kid.direction"), kid_room,
                            guard["x"], guard["direction"], guard["room"])
    out = np.full((len(kid), 8), NOT_APPLICABLE, np.int64)
    out[:, 0] = active.astype(np.int64)
    out[active, 1] = clip_distance(distance)[active]
    out[active, 2] = np.clip(guard["curr_row"] - kid_row, -DROW_CLIP, DROW_CLIP)[active]
    out[active, 3] = (guard["direction"] == column(kid, kid_columns, "Kid.direction")).astype(np.int64)[active]
    out[active, 4] = guard["frame"][active]
    out[active, 5] = guard["action"][active]
    out[active, 6] = guard["sword"][active]
    out[active, 7] = guard["alive"][active]
    return out


def level_door_open(fg, bg):
    """(N, 1): a level door is fully open. The engine's up_pressed checks this before the exit stairs."""
    n = len(fg)
    types = (np.asarray(fg, np.int64) & 0x1F).reshape(n, -1)
    modifiers = np.asarray(bg, np.int64).reshape(n, -1)
    is_open = (types == TILE_LEVEL_DOOR) & (modifiers >= LEVEL_DOOR_OPEN_MOD)
    return is_open.any(1).astype(np.int64)[:, None]


def kid_head_inputs(level: Level, state, kid_columns, extra, mobs_next):
    """-> kid fields (N, 34), the 15 window cells (N, 15, len(CELL_FIELDS)) and collision rows (N, 2)."""
    kid = state.kid
    rooms = state.room
    n = len(rooms)
    kid_fields = np.stack([kid_input(kid, kid_columns, name) for name in KID_INPUTS + list(extra)], 1)
    guard = {field: state.guard[:, k] for k, field in enumerate(CHAR_FIELDS)}
    guard_fields = kid_guard_inputs(kid, kid_columns, rooms, guard, state.guard_active())
    kid_fields = np.concatenate([kid_fields, guard_fields, level_door_open(state.fg, state.bg)], 1)

    types, modifiers = level.area_tiles(state.fg, state.bg, rooms)
    trobs = level.area_trobs(state.trob, rooms, TROB_NONE)
    col, row = kid_tile(kid, kid_columns)
    win_rows, win_cols = window_cells(level, col, row, column(kid, kid_columns, "Kid.direction"))
    batch = np.arange(n)[:, None, None]
    flat_rows = win_rows.reshape(n, -1)
    flat_cols = win_cols.reshape(n, -1)

    cells = np.zeros((n, flat_rows.shape[1], len(CELL_FIELDS)), np.int64)
    cell_type = types[batch, win_rows, win_cols].reshape(n, -1)
    cell_mod = modifiers[batch, win_rows, win_cols].reshape(n, -1)
    cells[:, :, 0] = cell_type
    cells[:, :, 1] = np.where(np.isin(cell_type, WINDOW_MOD_TYPES), cell_mod, 0)
    codes = np.zeros(win_rows.shape, np.int64)
    for room in np.unique(rooms):
        ticks = np.flatnonzero(rooms == room)
        codes[ticks] = level.room_codes(int(room))[win_rows[ticks], win_cols[ticks]]
    cells[:, :, 2] = codes.reshape(n, -1)
    cells[:, :, 3] = trobs[batch, win_rows, win_cols].reshape(n, -1)

    # falling pieces after this tick's fall
    cells[:, :, 4] = NO_PIECE
    cells[:, :, 5] = NO_PIECE
    piece_cells = piece_area_cells(level, mobs_next, rooms)
    heights = y_in_row(mobs_next)
    for m in range(mobs_next.shape[1]):
        here = (piece_cells[:, m, 0][:, None] == flat_rows) & (piece_cells[:, m, 1][:, None] == flat_cols)
        cells[:, :, 4] = np.where(here, mobs_next[:, m, MOB_SPEED][:, None], cells[:, :, 4])
        cells[:, :, 5] = np.where(here, heights[:, m][:, None], cells[:, :, 5])

    # The collision memory is per room column; a window cell matches by row, room and column.
    collision_row = state.coll_rows[:, 1]
    cells[:, :, 6] = UNCHECKED
    cells[:, :, 7] = UNCHECKED
    memory = {name: state.coll[:, k] for k, name in enumerate(COLL_ARRAYS)}
    for room in np.unique(rooms):
        ticks = np.flatnonzero(rooms == room)
        sources = level.sources(int(room))
        for c in range(flat_rows.shape[1]):
            i = flat_rows[ticks, c]
            j = flat_cols[ticks, c]
            src_room = sources[i, j, 0]
            src_col = sources[i, j, 1] % ROOM_COLS
            offset = np.array(level.area.rows)[i] - collision_row[ticks]
            for relative_row in (-1, 0, 1):
                use = (offset == relative_row) & (src_room > 0)
                if not use.any():
                    continue
                match = use & (memory[COLL_ROOM_ARRAY[relative_row]][ticks, src_col] == src_room)
                flags = memory[COLL_FLAG_ARRAY[relative_row]][ticks, src_col]
                cells[ticks[match], c, 6] = flags[match]
            use = (offset == 0) & (src_room > 0)
            match = use & (memory["prev_coll_room"][ticks, src_col] == src_room)
            flags = memory["prev_coll_flags"][ticks, src_col]
            cells[ticks[match], c, 7] = flags[match]

    # edge_type is not an input: the engine recomputes it before every read.
    scalars = np.stack([state.coll_rows[:, 1] - row, state.coll_rows[:, 2] - row], 1)
    return kid_fields, cells, scalars


def object_inputs(level: Level, mod_kinds, state, kid_next, kid_columns, room_move, mobs_next, trob_next,
                  plate_timer_next):
    """Per tile slot of the layout of each row's room:
        own     (N, S, 11)        OBJECT_OWN at t
        kid     (N, S, 9)         the kid after this tick relative to the object (OBJECT_KID)
        pieces  (N, S, n_mob, 8)  the falling pieces before and after this tick's fall, relative to the object
        plates  (N, S, 3, 5)      a gate's linked plates, before and after this tick
        kind    (N, S)            index into KIND_NAMES, NO_KIND for padding
    """
    fg, bg, trob, rooms, mobs, plate_timer = state.fg, state.bg, state.trob, state.room, state.mobs, state.plate_timer
    area = level.area
    n = len(rooms)
    s_max = level.n_tile_slots
    own = {name: np.full((n, s_max), NOT_APPLICABLE, np.int64) for name in OBJECT_OWN}
    kind = np.full((n, s_max), NO_KIND, np.int64)
    mod_kind_indices = [KIND_NAMES.index(name) for name in mod_kinds]
    types, _ = level.area_tiles(fg, bg, rooms)
    for room in np.unique(rooms):
        ticks = np.flatnonzero(rooms == room)
        for s, (cell, i, j) in enumerate(level.slot_tiles(int(room))):
            r, tile = cell[0] - 1, cell[1] * ROOM_COLS + cell[2]
            type_now = np.asarray(fg[ticks, r, tile], np.int64) & TILE_TYPE_MASK
            kind[ticks, s] = kind_index_of_types(type_now)
            own["type"][ticks, s] = type_now
            own["mod"][ticks, s] = np.where(np.isin(kind[ticks, s], mod_kind_indices), bg[ticks, r, tile], 0)
            own["trob"][ticks, s] = trob[ticks, r, tile]
            if cell in level.plate_index:
                own["timer"][ticks, s] = plate_timer[ticks, level.plate_index[cell]]
            for k in range(1, ABOVE_ROWS + 1):
                own[f"above_{k}"][ticks, s] = types[ticks, i - k, j] if i - k >= 0 else TILE_WALL

    # the kid after this tick, in the coordinates of the room at t
    col_next, row_next = kid_tile(kid_next, kid_columns)
    move_drow, move_dcol = room_move_offset(room_move)
    col_next = col_next + move_dcol
    row_next = row_next + move_drow
    yoff = kid_input(kid_next, kid_columns, "kid_yoff_from_y")
    xoff = kid_input(kid_next, kid_columns, "kid_xoff")
    x_before = column(state.kid, kid_columns, "Kid.x")
    x_before_kinds = [KIND_NAMES.index(name) for name in KID_X_BEFORE_KINDS]
    kid_driven = [KIND_NAMES.index(name) for name in KID_DRIVEN_KINDS]
    kid = np.full((n, s_max, len(OBJECT_KID)), NOT_APPLICABLE, np.int64)
    for room in np.unique(rooms):
        ticks = np.flatnonzero(rooms == room)
        for s, (cell, i, j) in enumerate(level.slot_tiles(int(room))):
            object_row = area.rows[i]
            object_col = area.cols[j]
            drow = row_next[ticks] - object_row
            dcol = col_next[ticks] - object_col
            far = (np.abs(drow) > KID_OFFSET_CLIP) | (np.abs(dcol) > KID_OFFSET_CLIP)
            kid[ticks, s, 0] = column(kid_next, kid_columns, "Kid.frame")[ticks]
            kid[ticks, s, 1] = column(kid_next, kid_columns, "Kid.action")[ticks]
            kid[ticks, s, 2] = column(kid_next, kid_columns, "Kid.direction")[ticks]
            kid[ticks, s, 3] = xoff[ticks]
            kid[ticks, s, 4] = yoff[ticks]
            kid[ticks, s, 5] = np.where(far, FAR, drow)
            kid[ticks, s, 6] = np.where(far, FAR, dcol)
            col_in_kid_room = object_col - move_dcol[ticks]
            kid[ticks, s, 7] = ((col_in_kid_room >= 0) & (col_in_kid_room < ROOM_COLS)).astype(np.int64)
            dx_before = x_before[ticks] - (SCREEN_LEFT_X + TILE_W * object_col)
            dx_before = np.where(np.abs(dx_before) > TILE_W * KID_OFFSET_CLIP, FAR, dx_before)
            kid[ticks, s, 8] = np.where(np.isin(kind[ticks, s], x_before_kinds), dx_before, NOT_APPLICABLE)

            for name, neighbour_j in (("left", j - 1), ("right", j + 1)):
                inside = 0 <= neighbour_j < area.n_cols
                own[name][ticks, s] = types[ticks, i, neighbour_j] if inside else TILE_WALL
            # up to 3 cells of the object's column toward the kid's row, for the kinds the kid drives
            reads_column = np.isin(kind[ticks, s], kid_driven)
            step = np.sign(drow)
            rows_toward = np.minimum(np.abs(drow), TOWARD_KID_ROWS)
            for k in range(1, TOWARD_KID_ROWS + 1):
                cell_i = i + step * k
                inside = (cell_i >= 0) & (cell_i < area.n_rows)
                tile = np.where(inside, types[ticks, np.clip(cell_i, 0, area.n_rows - 1), j], TILE_WALL)
                own[f"toward_kid_{k}"][ticks, s] = np.where((rows_toward >= k) & reads_column, tile, NOT_APPLICABLE)
    own = np.stack([own[name] for name in OBJECT_OWN], -1)

    # A piece that lands is removed in the same tick, so its state before the fall is what shows the landing.
    n_mob = mobs_next.shape[1]
    pieces = np.full((n, s_max, n_mob, len(PIECE_FIELDS)), NO_PIECE, np.int64)
    cells_now = piece_area_cells(level, mobs, rooms)
    cells_next = piece_area_cells(level, mobs_next, rooms)
    heights_now = y_in_row(mobs)
    heights_next = y_in_row(mobs_next)
    for room in np.unique(rooms):
        ticks = np.flatnonzero(rooms == room)
        for s, (cell, i, j) in enumerate(level.slot_tiles(int(room))):
            for m in range(n_mob):
                present_now = (mobs[ticks, m, MOB_PRESENT] == 1) & (cells_now[ticks, m, 0] >= 0)
                present_next = (mobs_next[ticks, m, MOB_PRESENT] == 1) & (cells_next[ticks, m, 0] >= 0)
                where = np.where(present_now[:, None], cells_now[ticks, m], cells_next[ticks, m])
                drow = where[:, 0] - i
                dcol = where[:, 1] - j
                far = (np.abs(drow) > PIECE_OFFSET_CLIP) | (np.abs(dcol) > PIECE_OFFSET_CLIP)
                values = np.stack([
                    np.where(far, FAR, drow), np.where(far, FAR, dcol),
                    present_now.astype(np.int64),
                    np.where(present_now, mobs[ticks, m, MOB_SPEED], NO_PIECE),
                    np.where(present_now, heights_now[ticks, m], NO_PIECE),
                    present_next.astype(np.int64),
                    np.where(present_next, mobs_next[ticks, m, MOB_SPEED], NO_PIECE),
                    np.where(present_next, heights_next[ticks, m], NO_PIECE)], 1)
                any_piece = present_now | present_next
                pieces[ticks[any_piece], s, m] = values[any_piece]
    pieces = sort_sets(pieces)

    plates = np.full((n, s_max, MAX_LINKED_PLATES, len(PLATE_FIELDS)), NOT_APPLICABLE, np.int64)
    gate = KIND_NAMES.index("gate")
    for room in np.unique(rooms):
        ticks = np.flatnonzero(rooms == room)
        for s, (cell, i, j) in enumerate(level.slot_tiles(int(room))):
            is_gate = kind[ticks, s] == gate
            if not is_gate.any():
                continue
            linked = level.linked_plates.get(cell, [])
            if len(linked) > MAX_LINKED_PLATES:
                raise RuntimeError(f"gate {cell} has {len(linked)} plates")
            gate_ticks = ticks[is_gate]
            for p, plate in enumerate(linked):
                r, tile = plate[0] - 1, plate[1] * ROOM_COLS + plate[2]
                k = level.plate_index[plate]
                values = np.stack([np.full(len(ticks), level.type0(*plate)),
                                   plate_timer_next[ticks, k], trob_next[ticks, r, tile],
                                   plate_timer[ticks, k], trob[ticks, r, tile]], 1)
                plates[gate_ticks, s, p] = values[is_gate]
            plates[gate_ticks, s] = sort_sets(plates[gate_ticks, s])

    for k, kind_name in enumerate(KIND_NAMES):
        this_kind = kind == k
        if "kid" not in KIND_DRIVERS[kind_name]:
            kid[this_kind] = NOT_APPLICABLE
        if "pieces" not in KIND_DRIVERS[kind_name]:
            pieces[this_kind] = NO_PIECE
    return dict(own=own, kid=kid, pieces=pieces, plates=plates, kind=kind)


def piece_inputs(level: Level, fg, trob, mobs):
    """Per falling piece: speed, height in its row, type, the tile it is in and below it, and its tile's trob."""
    n, n_mob = mobs.shape[:2]
    out = np.full((n, n_mob, 6), NOT_APPLICABLE, np.int64)
    present = mobs[:, :, MOB_PRESENT] == 1
    heights = y_in_row(mobs)
    for k, m in zip(*np.nonzero(present)):
        room = int(mobs[k, m, MOB_ROOM])
        row = int(mobs[k, m, MOB_ROW])
        col = int(mobs[k, m, MOB_XH]) // 4
        out[k, m, 0] = mobs[k, m, MOB_SPEED]
        out[k, m, 1] = heights[k, m]
        out[k, m, 2] = mobs[k, m, MOB_TYPE]
        if room <= 0:
            out[k, m, 3] = ROOM_OUTSIDE * 100
            out[k, m, 4] = ROOM_OUTSIDE * 100
            out[k, m, 5] = TROB_NONE
            continue
        out[k, m, 3] = int(fg[k, room - 1, row * ROOM_COLS + col]) & TILE_TYPE_MASK
        out[k, m, 5] = trob[k, room - 1, row * ROOM_COLS + col]
        below_room, below_row, below_col = find_room_of_tile(level.roomlinks, room, row + 1, col)
        out[k, m, 4] = TILE_WALL if below_room == 0 else (
            int(fg[k, below_room - 1, below_row * ROOM_COLS + below_col]) & TILE_TYPE_MASK)
    return out, present


def clip_distance(distance):
    distance = np.asarray(distance, np.int64)
    out = np.clip(distance, *DIST_CLIP)
    out = np.where(distance < DIST_CLIP[0], FAR_BEHIND, out)
    out = np.where(distance > DIST_CLIP[1], FAR_AHEAD, out)
    return np.where(distance == OTHER_ROOM, OTHER_ROOM, out)


def opp_distance(char_x, char_dir, char_room, opp_x, opp_dir, opp_room):
    """guard.char_opp_dist for arrays."""
    distance = np.asarray(opp_x, np.int64) - np.asarray(char_x, np.int64)
    distance = np.where(np.asarray(char_dir) < 0, -distance, distance)
    distance = np.where((distance >= 0) & (np.asarray(char_dir) != np.asarray(opp_dir)), distance + 13, distance)
    return np.where(np.asarray(char_room) != np.asarray(opp_room), OTHER_ROOM, distance)


def guard_tile(x):
    """Tile column of a guard's x, and the offset inside it."""
    return np.divmod(np.asarray(x, np.int64) - TILE_MIDX - SCREEN_LEFT_X, TILE_W)


def guard_window(level: Level, guard, fg, bg, trob, rooms):
    """(N, 15, 4): type, modifier (gates and loose floors), room code and trob of the 15 cells around the guard.
    Cells outside the area read as a wall outside the level."""
    area = level.area
    n = len(rooms)
    types, modifiers = level.area_tiles(fg, bg, rooms)
    trobs = level.area_trobs(trob, rooms, TROB_NONE)
    col, _ = guard_tile(guard["x"])
    row = np.asarray(guard["curr_row"], np.int64)
    front = np.where(np.asarray(guard["direction"]) < 0, -1, 1)
    batch = np.arange(n)
    out = np.zeros((n, len(WINDOW_ROWS) * len(WINDOW_COLS), 4), np.int64)
    c = 0
    for dr in WINDOW_ROWS:
        for dc in WINDOW_COLS:
            i = row + dr - area.row0
            j = col + dc * front - area.col0
            inside = (i >= 0) & (i < area.n_rows) & (j >= 0) & (j < area.n_cols)
            i = np.clip(i, 0, area.n_rows - 1)
            j = np.clip(j, 0, area.n_cols - 1)
            cell_type = types[batch, i, j]
            codes = np.zeros(n, np.int64)
            for room in np.unique(rooms):
                here = rooms == room
                codes[here] = level.room_codes(int(room))[i[here], j[here]]
            out[:, c, 0] = np.where(inside, cell_type, TILE_WALL)
            out[:, c, 1] = np.where(inside & np.isin(cell_type, WINDOW_MOD_TYPES), modifiers[batch, i, j], 0)
            out[:, c, 2] = np.where(inside, codes, ROOM_OUTSIDE)
            out[:, c, 3] = np.where(inside, trobs[batch, i, j], 0)
            c += 1
    return out


def guard_head_inputs(level: Level, guard, guard_values, kid_moved, kid_columns, kid_room, kid_sword_strike, notice,
                      can_see, fg, bg, trob):
    """Inputs of the guard's policy and dynamics heads. guard: the guard at t, field -> (N,); kid_moved: the kid
    after his own update."""
    distance = opp_distance(guard["x"], guard["direction"], guard["room"], column(kid_moved, kid_columns, "Kid.x"),
                            column(kid_moved, kid_columns, "Kid.direction"), kid_room)
    kid_row = y_to_row(column(kid_moved, kid_columns, "Kid.y"))
    _, xoff = guard_tile(guard["x"])
    values = dict(
        xoff=xoff,
        yoff=height_above_floor(np.asarray(guard["y"], np.int64), np.asarray(guard["curr_row"], np.int64)),
        guard_frame=guard["frame"], guard_action=guard["action"], guard_sword=guard["sword"],
        guard_alive=guard["alive"], guard_charid=guard["charid"],
        hp=guard_values["hp"], refrac=np.clip(guard_values["refrac"], 0, 20),
        justblocked=guard_values["justblocked"], droppedout=guard_values["droppedout"], skill=guard_values["skill"],
        notice=notice, can_see=can_see, kid_sword_strike=kid_sword_strike,
        kid_dist=clip_distance(distance),
        kid_drow=np.clip(kid_row - guard["curr_row"], -DROW_CLIP, DROW_CLIP),
        kid_same_direction=(column(kid_moved, kid_columns, "Kid.direction") == guard["direction"]).astype(np.int64),
        kid_frame=column(kid_moved, kid_columns, "Kid.frame"), kid_action=column(kid_moved, kid_columns, "Kid.action"),
        kid_sword=column(kid_moved, kid_columns, "Kid.sword"), kid_alive=column(kid_moved, kid_columns, "Kid.alive"))
    for field in ("direction", "frame", "curr_seq", "action", "fall_x", "fall_y", "repeat", "sword", "alive",
                  "charid"):
        values[field] = guard[field]
    policy = np.stack([np.asarray(values[name], np.int64) for name in POLICY_FIELDS], 1)
    dynamics = np.stack([np.asarray(values[name], np.int64) for name in GUARD_IN_FIELDS], 1)
    return policy, dynamics, guard_window(level, guard, fg, bg, trob, kid_room)
