"""The engine's fixed guard rules, ported from SDLPoP (vanilla rules, fixes and enhancements off).

    can_guard_see_kid   seg003.c check_can_guard_see_kid
    resolve_swords      seg002.c check_sword_hurting, check_sword_hurt, take_hp, do_delta_hp
    room changes        seg002.c exit_room, leave_guard, follow_guard, enter_guard, check_guard_fallout

The animation a character gets from a sword hit, and the frame a stored guard comes back with, come from the
engine's sequence table. Instead of porting it, the dynamics checkpoint holds two small lookup tables for them
(ReactionTable, EnterTable).

A character is a dict with the keys CHAR_FIELDS (the engine's char_type).
"""
from __future__ import annotations

from popwm.collision import FIRST_ONSCREEN_COLUMN, TILE_MIDX, X_BUMP, get_tile, tile_div_mod
from popwm.level import (N_ROOMS, ROOM_COLS, TILE_CHOMPER, TILE_GATE, TILE_LOOSE_FLOOR, TILE_WALL, find_room_of_tile,
                         tile_is_floor)
from popwm.sprites import TILE_W, Y_LAND

CHAR_FIELDS = ["x", "y", "direction", "frame", "curr_seq", "action", "fall_x", "fall_y", "repeat", "curr_col",
               "curr_row", "room", "charid", "sword", "alive"]

DIR_NONE = 56
DIR_RIGHT = 0
SWORD_DRAWN = 2
ACTION_RUN_JUMP = 1
ACTION_HURT = 99
CHARID_KID = 0
CHARID_SHADOW = 1
CHARID_GUARD = 2
CHARID_SKELETON = 4
CHARID_MOUSE = 24

FRAME_STRIKE_3 = 153
FRAME_POKING = 154
FRAME_PARRY = 161
FRAME_PARRY_150 = 150
FRAME_GUARD_STAND_INACTIVE = 166
SEQ_GUARD_STAND_INACTIVE = 6569
FRAME_EXIT_STAIRS_3 = 219
FRAME_DEAD_GUARD = 185
DEAD_FRAMES = (185, 177, 178)

TILE_DOORTOP_WITH_FLOOR = 7
TILE_DOORTOP = 12
GATE_OPEN_ENOUGH = 112
GUARD_FALLOUT_Y = 211
NO_GUARD_TILE = 30

LEVEL_NUMBER = 1
GUARD_HP_OF_LEVEL = (4, 3, 3, 3, 3, 4, 5, 4, 4, 5, 5, 5, 4, 6, 0, 0)
REFRACTIMER = (16, 16, 16, 16, 8, 8, 8, 8, 0, 8, 0, 0)
EXTRASTRENGTH = (0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0)
NUM_GUARD_SKILLS = 12

REACTION_FIELDS = ["frame", "curr_seq", "action", "fall_x", "fall_y", "y"]
KEEP = "keep"


def char_opp_dist(char, opp):
    """> 0 if opp is in front of char, < 0 behind, 999 in another room."""
    if char["room"] != opp["room"]:
        return 999
    distance = opp["x"] - char["x"]
    if char["direction"] < DIR_RIGHT:
        distance = -distance
    if distance >= 0 and char["direction"] != opp["direction"]:
        distance += 13
    return distance


def kid_frame_counts(frame):
    """The kid takes part in guard checks unless he is gone or on the exit stairs."""
    return frame != 0 and (frame < FRAME_EXIT_STAIRS_3 or frame >= 229)


def can_guard_see_kid(kid, guard, fg, bg, roomlinks):
    """0: cannot see the kid, 1: sees him but will not come, 2: sees him and will come."""
    if guard["charid"] == CHARID_MOUSE:
        return 0
    guard_kind_ok = guard["charid"] != CHARID_SHADOW or LEVEL_NUMBER == 12
    both_alive = kid["alive"] < 0 and guard["alive"] < 0
    same_place = kid["room"] == guard["room"] and kid["curr_row"] == guard["curr_row"]
    if not (guard_kind_ok and kid_frame_counts(kid["frame"]) and guard["direction"] != DIR_NONE and both_alive
            and same_place):
        return 0

    def tile_at_kid(xpos):
        col = tile_div_mod(xpos - TILE_MIDX)
        tile_type, src_room, _ = get_tile(fg, roomlinks, kid["room"], col, kid["curr_row"])
        modifier = 0
        if src_room > 0:
            room, row, column = find_room_of_tile(roomlinks, kid["room"], kid["curr_row"], col)
            modifier = int(bg[room - 1, row * ROOM_COLS + column])
        return tile_type, modifier

    result = 2
    left_pos = X_BUMP[kid["curr_col"] + FIRST_ONSCREEN_COLUMN] + TILE_MIDX
    right_pos = X_BUMP[guard["curr_col"] + FIRST_ONSCREEN_COLUMN] + TILE_MIDX
    if left_pos > right_pos:
        left_pos, right_pos = right_pos, left_pos
    if tile_at_kid(left_pos)[0] == TILE_CHOMPER:
        left_pos += TILE_W
    if tile_at_kid(right_pos)[0] == TILE_GATE:
        right_pos -= TILE_W
    while left_pos <= right_pos:
        tile_type, modifier = tile_at_kid(left_pos)
        if tile_type in (TILE_WALL, TILE_DOORTOP_WITH_FLOOR, TILE_DOORTOP):
            return 0
        closed_gate = tile_type == TILE_GATE and modifier < GATE_OPEN_ENOUGH
        if tile_type in (TILE_LOOSE_FLOOR, TILE_CHOMPER) or closed_gate or not tile_is_floor(tile_type):
            result = 1
        left_pos += TILE_W
    return result


class ReactionTable:
    """For each sword event ("hit", "killed", "parried") and animation field: keep the value or set a constant."""

    def __init__(self, entries):
        self.entries = {tuple(key.split("|")): value for key, value in entries.items()}

    def apply(self, event, char):
        out = dict(char)
        for field in REACTION_FIELDS:
            value = self.entries.get((event, field), KEEP)
            if value != KEEP:
                out[field] = value
        return out


class EnterTable:
    """A guard stored mid-sequence (it was not alive when the kid left) gets this frame and sequence back:
    stored curr_seq -> (frame, curr_seq)."""

    def __init__(self, entries):
        self.entries = {int(k): tuple(v) for k, v in entries.items()}


def check_hurting(char, opp, reactions):
    """char strikes at opp. Changes both in place: opp gets ACTION_HURT, or char's strike is parried."""
    if char["sword"] != SWORD_DRAWN or char["curr_row"] != opp["curr_row"]:
        return
    if char["frame"] not in (FRAME_STRIKE_3, FRAME_POKING):
        return
    distance = char_opp_dist(char, opp)
    opp_parrying = opp["frame"] in (FRAME_PARRY, FRAME_PARRY_150)
    if 0 <= distance < 29 and opp_parrying:
        opp["frame"] = FRAME_PARRY
        parried = reactions.apply("parried", char)
        char.clear()
        char.update(parried)
        return "parried"
    if char["frame"] == FRAME_POKING:
        min_hurt_range = 8 if opp["sword"] < SWORD_DRAWN else 12
        if min_hurt_range <= distance < 29:
            opp["action"] = ACTION_HURT


def take_hp(count, hp):
    """The engine sets the hit-point delta rather than adding to it."""
    if count >= hp:
        return -hp, True
    return -count, False


def hurt_by_sword(char, hp, reactions):
    """-> (char after the hit, hit-point delta or None)."""
    if char["alive"] >= 0:
        return dict(char), None
    if char["sword"] != SWORD_DRAWN:
        delta, _ = take_hp(100, hp)
        event = "killed"
    else:
        if char["charid"] == CHARID_SKELETON:
            return reactions.apply("hit", char), None
        delta, dead = take_hp(1, hp)
        event = "killed" if dead else "hit"
    return reactions.apply(event, char), delta


def resolve_swords(kid, guard, kid_hp_now, guard_hp_now, kid_hp_after_move, guard_hp_after_move, refrac, justblocked,
                   guard_skill, reactions):
    """The sword part of a tick, from both characters after their own update.

    kid_hp_now / guard_hp_now are the hit points at the start of the tick (the engine's take_hp reads them);
    the *_after_move ones include falls and spikes but no sword hit."""
    kid = dict(kid)
    guard = dict(guard)
    if kid_frame_counts(kid["frame"]):
        if check_hurting(guard, kid, reactions) == "parried":
            justblocked = 4
        check_hurting(kid, guard, reactions)

    kid_hp = kid_hp_after_move
    guard_hp = guard_hp_after_move
    if guard["action"] == ACTION_HURT:
        if kid["action"] == ACTION_HURT:
            kid["action"] = ACTION_RUN_JUMP
        guard, delta = hurt_by_sword(guard, guard_hp_now, reactions)
        if delta is not None:
            guard_hp = guard_hp_now + delta
        refrac = REFRACTIMER[guard_skill]
    elif kid["action"] == ACTION_HURT:
        kid, delta = hurt_by_sword(kid, kid_hp_now, reactions)
        if delta is not None:
            kid_hp = kid_hp_now + delta
    return dict(kid=kid, guard=guard, kid_hp=kid_hp, guard_hp=guard_hp, guard_refrac=refrac, justblocked=justblocked)


class GuardSlots:
    """The level's per-room guards (level.guards_*): 7 arrays of one byte per room, kept up to date as guards are
    stored, follow the kid or fall out."""

    FIELDS = ("tile", "dir", "x", "seq_lo", "skill", "seq_hi", "color")
    SIZE = len(FIELDS) * N_ROOMS

    def __init__(self, values):
        self.values = {name: [int(v) for v in values[name]] for name in self.FIELDS}

    @staticmethod
    def from_bytes(data):
        return GuardSlots({name: data[k * N_ROOMS: (k + 1) * N_ROOMS] for k, name in enumerate(GuardSlots.FIELDS)})

    def copy(self):
        return GuardSlots(self.values)

    def get(self, name, room):
        return self.values[name][room - 1]

    def set(self, name, room, value):
        self.values[name][room - 1] = int(value) & 0xFF


def guard_hp_of_skill(skill):
    return EXTRASTRENGTH[skill] + GUARD_HP_OF_LEVEL[LEVEL_NUMBER]


def leave_guard(guard, slots: GuardSlots):
    """Store the guard in its room's slot; it is no longer active."""
    if guard["direction"] == DIR_NONE or guard["charid"] in (CHARID_SHADOW, CHARID_MOUSE):
        return dict(guard)
    room = guard["room"]
    row = guard["curr_row"]
    if row < 0:
        tile = -1
    elif row >= 3:
        tile = NO_GUARD_TILE
    else:
        tile = row * ROOM_COLS
    slots.set("tile", room, tile)
    slots.set("x", room, guard["x"])
    slots.set("dir", room, guard["direction"])
    if guard["alive"] < 0:
        slots.set("seq_hi", room, 0)
    else:
        slots.set("seq_lo", room, guard["curr_seq"] & 0xFF)
        slots.set("seq_hi", room, guard["curr_seq"] >> 8)
    out = dict(guard)
    out["direction"] = DIR_NONE
    return out


def guard_follows(guard, kid_room, leave_direction, slots: GuardSlots):
    """exit_room: does a guard with a drawn sword follow the kid out through leave_direction (left, right, up,
    down)?"""
    if not (guard["alive"] < 0 and guard["sword"] == SWORD_DRAWN):
        return False
    if not 1 <= kid_room <= N_ROOMS:
        return False
    if not (slots.get("tile", kid_room) >= NO_GUARD_TILE or slots.get("seq_hi", kid_room) != 0):
        return False
    if leave_direction == 0:
        return guard["x"] < 91
    if leave_direction == 1:
        return guard["x"] >= 165
    if leave_direction == 2:
        return guard["curr_row"] < 0
    return guard["curr_row"] >= 3


def y_to_row_mod4(y):
    return ((y + 60) // 63) % 4 - 1


def follow_guard(guard, kid_room, leave_direction, roomlinks, slots: GuardSlots):
    slots.set("tile", kid_room, 0xFF)
    slots.set("tile", guard["room"], 0xFF)
    out = dict(guard)
    out["room"] = int(roomlinks[guard["room"] - 1][leave_direction]) if guard["room"] > 0 else 0
    if leave_direction == 0:
        out["x"] = guard["x"] + 140
    elif leave_direction == 1:
        out["x"] = guard["x"] - 140
    elif leave_direction == 2:
        out["y"] = guard["y"] + 189
        out["curr_row"] = y_to_row_mod4(out["y"])
    else:
        out["y"] = guard["y"] - 189
        out["curr_row"] = y_to_row_mod4(out["y"])
    return out


def enter_guard(room, slots: GuardSlots, enter_table: EnterTable, char_before):
    """The guard of `room` from its slot, or (None, None) if the room has none. char_before is the character the
    engine's Char holds when enter_guard runs; a stored guard keeps its sword from it.
    -> (guard, dict of skill, color, hp, hp_max, refrac, justblocked, reset_notice)."""
    tile = slots.get("tile", room)
    if tile >= NO_GUARD_TILE:
        return None, None
    guard = dict(char_before)
    guard["room"] = room
    guard["curr_row"] = tile // ROOM_COLS
    guard["y"] = int(Y_LAND[guard["curr_row"] + 1])
    guard["x"] = slots.get("x", room)
    guard["curr_col"] = tile_div_mod(guard["x"] - TILE_MIDX)
    direction = slots.get("dir", room)
    guard["direction"] = direction - 256 if direction > 127 else direction
    guard["charid"] = CHARID_GUARD
    seq_hi = slots.get("seq_hi", room)
    if seq_hi == 0:
        guard["sword"] = 0
        guard["frame"], guard["curr_seq"] = FRAME_GUARD_STAND_INACTIVE, SEQ_GUARD_STAND_INACTIVE
    else:
        # Only a guard that was not alive is stored with a sequence, so an unknown one means a dead guard.
        stored = slots.get("seq_lo", room) + (seq_hi << 8)
        guard["frame"], guard["curr_seq"] = enter_table.entries.get(stored, (FRAME_DEAD_GUARD, stored))
    skill = slots.get("skill", room)
    if skill >= NUM_GUARD_SKILLS:
        skill = 3
    info = dict(skill=skill, color=slots.get("color", room) & 0x0F)
    if guard["frame"] in DEAD_FRAMES:
        guard["alive"] = 1
        info.update(hp=0, hp_max=None, refrac=None, justblocked=None, reset_notice=False)
    else:
        guard["alive"] = -1
        hp = guard_hp_of_skill(skill)
        info.update(hp=hp, hp_max=hp, refrac=0, justblocked=0, reset_notice=True)
    guard["fall_y"] = 0
    guard["fall_x"] = 0
    guard["action"] = ACTION_RUN_JUMP
    return guard, info


def guard_falls_out(guard):
    return guard["direction"] != DIR_NONE and guard["y"] >= GUARD_FALLOUT_Y and guard["charid"] == CHARID_GUARD
