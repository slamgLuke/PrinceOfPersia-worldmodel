"""One tick of the world model, in the order the engine runs a tick (seg000.c play_frame):

    1. falling pieces       the piece head moves every falling loose floor
    2. the kid              the kid head moves the kid, before any sword hit
    3. collision memory     computed from the moved kid
    4. the guard            the policy head picks the guard's buttons (sampled), the guard head moves him
    5. swords               the engine's rules decide one sword event for both characters
    6. tiles                the object heads update plates and loose floors, then gates from the new plate timers;
                            a loose floor that collapses becomes a falling piece
    7. rooms                the kid's room move; the guard follows him, is stored, or a new room's guard appears
    8. torches              the flames advance by a table of observed transitions

The kid's death is terminal: once his hit points are 0 the state stays as it is.
"""
from __future__ import annotations

import numpy as np
import torch

from popwm import guard as rules
from popwm.collision import CollisionMemory, next_memory, row_of_y
from popwm.features import (GUARD_OUT_FIELDS, KIND_NAMES, KIND_OF_TYPE, NO_PIECE, OBJ_MOD, OBJ_TIMER, OBJ_TROB,
                            OBJ_TYPE, SAME_TYPE, guard_head_inputs, kid_head_inputs, kid_tile, object_inputs,
                            piece_inputs)
from popwm.guard import CHAR_FIELDS
from popwm.level import NOT_APPLICABLE, ROOM_COLS, TILE_EMPTY, TILE_LOOSE_FLOOR, Area, Level, wrapped_position
from popwm.networks import DynamicsNetwork, argmax_known
from popwm.sprites import Y_LAND, y_to_row
from popwm.state import (GUARD_STATE, MOB_PRESENT, MOB_ROOM, MOB_ROW, MOB_SPEED, MOB_TYPE, MOB_XH, MOB_Y,
                         Y_LOOSE_LAND, State)
from popwm.vocab import decode_fields, encode_fields, vocab_list

N_TORCH_FRAMES = 9
LAST_EXIT_STAIRS_FRAME = 228
KID_CHAR_FIELDS = ("x", "y", "direction", "frame", "curr_seq", "action", "fall_x", "fall_y", "repeat")
SWORD_FIELDS = KID_CHAR_FIELDS + ("sword", "alive")


class FlameTable:
    """How often each torch flame frame followed each other one in the training data."""

    def __init__(self, counts, torch_cells):
        counts = np.asarray(counts, np.float64)
        self.probabilities = counts / np.maximum(counts.sum(-1, keepdims=True), 1)
        self.torch_cells = torch_cells

    def step(self, bg, rng):
        bg = bg.copy()
        for room, row, col in self.torch_cells:
            tile = row * ROOM_COLS + col
            for i in range(len(bg)):
                frame = int(bg[i, room - 1, tile])
                if frame < N_TORCH_FRAMES and self.probabilities[frame].sum() > 0:
                    bg[i, room - 1, tile] = rng.choice(N_TORCH_FRAMES, p=self.probabilities[frame])
        return bg


class Vocabs:
    """The vocabularies of every input and output field of the dynamics network, as stored in its checkpoint."""

    def __init__(self, stored, guard_stored):
        for name, lists in stored.items():
            if name != "kid_output_names":
                setattr(self, name, vocab_list(lists))
        self.kid_output_names = list(stored["kid_output_names"])
        self.guard_policy = vocab_list(guard_stored["policy"])
        self.guard_in = vocab_list(guard_stored["guard"])
        self.guard_cell = vocab_list(guard_stored["cell"])
        self.guard_out = vocab_list(guard_stored["out"])


def place_piece(level: Level, source, offset):
    """(room, row, xh, y) of a falling piece from the cell it fell from and how far it has fallen."""
    room, source_row, col = (int(v) for v in source)
    dy, drow = (int(v) for v in offset)
    row = source_row + drow
    rooms_crossed = 0
    while row >= 3 and room > 0:
        row -= 3
        room = int(level.roomlinks[room - 1][3])
        rooms_crossed += 1
    y = Y_LOOSE_LAND[source_row + 1] + dy - 192 * rooms_crossed
    return room, row, 4 * col, y


class Dynamics:
    def __init__(self, network, vocabs, level, kid_columns, extra, mod_kinds, flames, reactions, enter_table,
                 device):
        self.network = network
        self.vocabs = vocabs
        self.level = level
        self.kid_columns = list(kid_columns)
        self.extra = list(extra)
        self.mod_kinds = set(mod_kinds)
        self.flames = flames
        self.reactions = reactions
        self.enter_table = enter_table
        self.device = device
        self.col = {name: k for k, name in enumerate(self.kid_columns)}
        # Hand-written rules against ghost pieces: a falling piece never goes back up, a fallen loose floor never
        # comes back.
        self.tilefix = False

    def tensor(self, array):
        return torch.from_numpy(np.ascontiguousarray(array)).to(self.device)

    def predict(self, logits):
        return torch.stack([argmax_known(l) for l in logits], -1).cpu().numpy()

    def dead(self, state: State):
        return state.kid[:, self.col["hitp_curr"]] == 0

    def level_complete(self, state: State, next_state: State):
        """The kid finished the exit stairs: the last stairs frame, then frame 0 (he is gone)."""
        frame = self.col["Kid.frame"]
        return (state.kid[:, frame] == LAST_EXIT_STAIRS_FRAME) & (next_state.kid[:, frame] == 0)

    def kid_char(self, kid_row, room):
        char = {field: int(kid_row[self.col[f"Kid.{field}"]]) for field in KID_CHAR_FIELDS}
        char["curr_col"] = int(kid_row[self.col["Kid.curr_col"]])
        char["curr_row"] = row_of_y(char["y"])
        char["room"] = int(room)
        char["charid"] = rules.CHARID_KID
        char["sword"] = int(kid_row[self.col["Kid.sword"]])
        char["alive"] = int(kid_row[self.col["Kid.alive"]])
        return char

    @torch.no_grad()
    def step(self, state: State, buttons, rng, guard_rng):
        """rng samples the torch flames, guard_rng the guard's buttons."""
        col = self.col
        nxt = state.copy()
        mobs_next, offset_next = self.move_pieces(state, nxt)

        kid_moved, room_moves = self.move_kid(state, buttons, mobs_next)
        for i in range(len(state)):
            memory = CollisionMemory.from_arrays(state.coll[i], state.coll_rows[i])
            memory = next_memory(memory, state.fg[i], self.level.roomlinks, int(state.room[i]),
                                 int(kid_moved[i, col["Kid.x"]]), int(kid_moved[i, col["Kid.direction"]]),
                                 int(kid_moved[i, col["Kid.frame"]]), int(kid_moved[i, col["Kid.action"]]),
                                 row_of_y(kid_moved[i, col["Kid.y"]]))
            memory.to_arrays(nxt.coll[i], nxt.coll_rows[i])

        kid_final = kid_moved.copy()
        self.move_guard_and_swords(state, nxt, kid_moved, kid_final, guard_rng)

        x, y = col["Kid.x"], col["Kid.y"]
        x_next, y_next = wrapped_position(state.kid[:, x], state.kid[:, y], kid_final[:, x] - state.kid[:, x],
                                          kid_final[:, y] - state.kid[:, y], room_moves)
        nxt.kid[:] = kid_final
        nxt.kid[:, x] = x_next
        nxt.kid[:, y] = y_next
        nxt.kid[:, col["Kid.curr_col"]], nxt.kid[:, col["Kid.curr_row"]] = kid_tile(nxt.kid, self.kid_columns)

        self.update_tiles(state, nxt, room_moves, mobs_next, offset_next)
        self.change_rooms(state, nxt)
        nxt.bg = self.flames.step(nxt.bg, rng)
        self.freeze_dead(state, nxt)
        return nxt

    def move_pieces(self, state, nxt):
        mobs_next = state.mobs.copy()
        offset_next = state.mob_offset.copy()
        raw, present = piece_inputs(self.level, state.fg, state.trob, state.mobs)
        if not present.any():
            return mobs_next, offset_next
        rows, slots = np.nonzero(present)
        logits = self.network.piece_forward(self.tensor(encode_fields(self.vocabs.piece_in, raw[rows, slots])))
        out = decode_fields(self.vocabs.piece_out, self.predict(logits))
        for k, (r, m) in enumerate(zip(rows, slots)):
            still_falling, d_dy, d_drow, speed, piece_type = out[k]
            # A piece's dy only ever grows (it drops once on entering the room below, but never back to 0), so
            # falling back to its start is the model restarting a piece that has landed.
            restarts = state.mob_offset[r, m, 0] > 0 and state.mob_offset[r, m, 0] + d_dy <= 0
            if still_falling != 1 or (self.tilefix and restarts):
                mobs_next[r, m] = NOT_APPLICABLE
                mobs_next[r, m, MOB_PRESENT] = 0
                offset_next[r, m] = NOT_APPLICABLE
                nxt.mob_source[r, m] = -1
                continue
            offset_next[r, m] = state.mob_offset[r, m] + (d_dy, d_drow)
            room, row, xh, y = place_piece(self.level, state.mob_source[r, m], offset_next[r, m])
            mobs_next[r, m, MOB_ROOM] = room
            mobs_next[r, m, MOB_ROW] = row
            mobs_next[r, m, MOB_XH] = xh
            mobs_next[r, m, MOB_Y] = y
            mobs_next[r, m, MOB_SPEED] = speed
            mobs_next[r, m, MOB_TYPE] = piece_type
        return mobs_next, offset_next

    def move_kid(self, state, buttons, mobs_next):
        """The kid after his own update, still in the coordinates of the room he started the tick in, and the
        room move."""
        col = self.col
        kid_fields, cells, scalars = kid_head_inputs(self.level, state, self.kid_columns, self.extra, mobs_next)
        logits = self.network.kid_forward(self.tensor(encode_fields(self.vocabs.kid, kid_fields)),
                                          self.tensor(np.asarray(buttons, np.int64)),
                                          self.tensor(encode_fields(self.vocabs.cell, cells)),
                                          self.tensor(encode_fields(self.vocabs.scalars, scalars)))
        out = decode_fields(self.vocabs.kid_out, self.predict(logits))
        names = self.vocabs.kid_output_names
        kid = state.kid.copy()
        kid[:, col["Kid.x"]] = state.kid[:, col["Kid.x"]] + out[:, names.index("Kid.x")]
        # Kid.y is predicted relative to the floor of his row, so a landing is exactly on the floor.
        floor = Y_LAND[np.clip(y_to_row(state.kid[:, col["Kid.y"]]) + 1, 0, 4)]
        kid[:, col["Kid.y"]] = floor + out[:, names.index("Kid.y")]
        for k, name in enumerate(names):
            if name not in ("Kid.x", "Kid.y", "room_move"):
                kid[:, col[name]] = out[:, k]
        kid[:, col["Kid.curr_col"]], _ = kid_tile(kid, self.kid_columns)
        for i in range(len(kid)):
            kid[i, col["Kid.curr_row"]] = row_of_y(kid[i, col["Kid.y"]])
        return kid, out[:, names.index("room_move")]

    def move_guard_and_swords(self, state, nxt, kid_moved, kid_final, guard_rng):
        col = self.col
        rows = np.flatnonzero(state.guard_active())
        if not len(rows):
            return
        guard = {field: state.guard[rows, k] for k, field in enumerate(CHAR_FIELDS)}
        can_see = np.zeros(len(rows), np.int64)
        for k, i in enumerate(rows):
            kid = self.kid_char(state.kid[i], state.room[i])
            kid["curr_row"] = int(state.kid[i, col["Kid.curr_row"]])
            can_see[k] = rules.can_guard_see_kid(kid, state.guard_char(i), state.fg[i], state.bg[i],
                                                 self.level.roomlinks)
        guard_values = dict(hp=state.guard_state[rows, GUARD_STATE.index("guardhp_curr")],
                            refrac=state.guard_state[rows, GUARD_STATE.index("guard_refrac")],
                            justblocked=state.guard_state[rows, GUARD_STATE.index("justblocked")],
                            droppedout=state.guard_state[rows, GUARD_STATE.index("droppedout")],
                            skill=state.guard_state[rows, GUARD_STATE.index("guard_skill")])
        policy, guard_fields, cells = guard_head_inputs(
            self.level, guard, guard_values, kid_moved[rows], self.kid_columns, state.room[rows],
            state.kid[rows, col["kid_sword_strike"]], kid_moved[rows, col["is_guard_notice"]], can_see,
            state.fg[rows], state.bg[rows], state.trob[rows])
        cells = self.tensor(encode_fields(self.vocabs.guard_cell, cells))

        logits = self.network.guard_policy(self.tensor(encode_fields(self.vocabs.guard_policy, policy)), cells)
        probabilities = torch.softmax(logits.float(), -1).cpu().numpy()
        control = np.zeros(len(rows), np.int64)
        for k in range(len(rows)):
            p = probabilities[k] / probabilities[k].sum()
            control[k] = int(guard_rng.choice(len(p), p=p))

        out = self.network.guard_dynamics(self.tensor(encode_fields(self.vocabs.guard_in, guard_fields)),
                                          self.tensor(control), cells)
        out = decode_fields(self.vocabs.guard_out, self.predict(out))
        field = {name: k for k, name in enumerate(GUARD_OUT_FIELDS)}
        for k, i in enumerate(rows):
            guard_moved = state.guard_char(i)
            guard_moved["x"] += int(out[k, field["dx"]])
            guard_moved["y"] += int(out[k, field["dy"]])
            guard_moved["curr_col"] += int(out[k, field["dcol"]])
            guard_moved["curr_row"] += int(out[k, field["drow"]])
            for name in SWORD_FIELDS[2:]:
                guard_moved[name] = int(out[k, field[name]])
            result = rules.resolve_swords(
                self.kid_char(kid_moved[i], state.room[i]), guard_moved,
                kid_hp_now=int(state.kid[i, col["hitp_curr"]]), guard_hp_now=state.guard_value(i, "guardhp_curr"),
                kid_hp_after_move=int(kid_moved[i, col["hitp_curr"]]),
                guard_hp_after_move=int(out[k, field["hp"]]), refrac=int(out[k, field["refrac"]]),
                justblocked=int(out[k, field["justblocked"]]), guard_skill=state.guard_value(i, "guard_skill"),
                reactions=self.reactions)
            for name in SWORD_FIELDS:
                kid_final[i, col[f"Kid.{name}"]] = result["kid"][name]
            kid_final[i, col["hitp_curr"]] = min(max(result["kid_hp"], 0), int(kid_moved[i, col["hitp_max"]]))
            kid_final[i, col["is_guard_notice"]] = int(out[k, field["notice"]])
            nxt.set_guard_char(i, result["guard"])
            nxt.set_guard_value(i, "guardhp_curr",
                                min(max(result["guard_hp"], 0), state.guard_value(i, "guardhp_max")))
            nxt.set_guard_value(i, "guard_refrac", result["guard_refrac"])
            nxt.set_guard_value(i, "justblocked", result["justblocked"])
            nxt.set_guard_value(i, "droppedout", int(out[k, field["droppedout"]]))
            nxt.set_guard_value(i, "can_guard_see_kid", int(can_see[k]))

    def predict_objects(self, raw):
        """Each tile slot's values after this tick, (N, S, 4), from the network of its kind."""
        n, s_max = raw["kind"].shape
        out = np.full((n, s_max, 4), NOT_APPLICABLE, np.int64)
        for kind_index, name in enumerate(KIND_NAMES):
            rows, slots = np.nonzero(raw["kind"] == kind_index)
            if not len(rows):
                continue
            pieces = raw["pieces"][rows, slots]
            plates = raw["plates"][rows, slots]
            logits = self.network.objects[name](
                self.tensor(encode_fields(self.vocabs.own, raw["own"][rows, slots])),
                self.tensor(encode_fields(self.vocabs.obj_kid, raw["kid"][rows, slots])),
                self.tensor(encode_fields(self.vocabs.piece_ctx, pieces)),
                self.tensor(pieces[..., 0] != NO_PIECE),
                self.tensor(encode_fields(self.vocabs.plate_ctx, plates)),
                self.tensor(plates[..., 0] != NOT_APPLICABLE))
            out[rows, slots] = decode_fields(self.vocabs.obj_out, self.predict(logits))
        return out

    def update_tiles(self, state, nxt, room_moves, mobs_next, offset_next):
        level = self.level
        raw = object_inputs(level, self.mod_kinds, state, nxt.kid, self.kid_columns, room_moves, mobs_next,
                            trob_next=state.trob, plate_timer_next=state.plate_timer)
        predicted = self.predict_objects(raw)

        # Gates react to their plates within the same tick, so they are predicted again from the new plates.
        trob_next = state.trob.copy()
        timer_next = state.plate_timer.copy()
        plate = KIND_NAMES.index("plate")
        for i in range(len(state)):
            for s, (cell, _, _) in enumerate(level.slot_tiles(int(state.room[i]))):
                if raw["kind"][i, s] != plate or cell not in level.plate_index:
                    continue
                trob_next[i, cell[0] - 1, cell[1] * ROOM_COLS + cell[2]] = predicted[i, s, OBJ_TROB]
                timer_next[i, level.plate_index[cell]] = predicted[i, s, OBJ_TIMER]
        gate_raw = object_inputs(level, self.mod_kinds, state, nxt.kid, self.kid_columns, room_moves, mobs_next,
                                 trob_next=trob_next, plate_timer_next=timer_next)
        is_gate = gate_raw["kind"] == KIND_NAMES.index("gate")
        predicted = np.where(is_gate[..., None], self.predict_objects(gate_raw), predicted)

        for i in range(len(state)):
            for s, (cell, _, _) in enumerate(level.slot_tiles(int(state.room[i]))):
                r, tile = cell[0] - 1, cell[1] * ROOM_COLS + cell[2]
                old_type = int(state.fg[i, r, tile]) & 0x1F
                new_type = predicted[i, s, OBJ_TYPE]
                new_type = old_type if new_type == SAME_TYPE else int(new_type)
                if self.tilefix and new_type == TILE_LOOSE_FLOOR and old_type != TILE_LOOSE_FLOOR:
                    new_type = old_type
                nxt.fg[i, r, tile] = (int(state.fg[i, r, tile]) & 0xE0) | new_type
                kind_now = KIND_NAMES[int(raw["kind"][i, s])]
                kind_next = KIND_OF_TYPE.get(new_type, "other")
                if kind_now in self.mod_kinds and kind_next in self.mod_kinds:
                    nxt.bg[i, r, tile] = int(predicted[i, s, OBJ_MOD])
                nxt.trob[i, r, tile] = int(predicted[i, s, OBJ_TROB])
                if cell in level.plate_index:
                    nxt.plate_timer[i, level.plate_index[cell]] = int(predicted[i, s, OBJ_TIMER])
                if kind_now == "loose" and old_type == TILE_LOOSE_FLOOR and new_type == TILE_EMPTY:
                    self.spawn_piece(i, cell, mobs_next, offset_next, nxt)
            new_room = level.room_after_move(int(state.room[i]), int(room_moves[i]))
            nxt.room[i] = new_room if new_room != 0 else state.room[i]
        nxt.mobs = mobs_next
        nxt.mob_offset = offset_next

    def spawn_piece(self, i, cell, mobs_next, offset_next, nxt):
        """A collapsing loose floor becomes a falling piece in the first free slot, at its own tile."""
        free = [m for m in range(self.level.n_mob_slots) if mobs_next[i, m, MOB_PRESENT] != 1]
        if not free:
            raise RuntimeError("no free slot for a collapsing loose floor")
        room, row, col = cell
        mobs_next[i, free[0]] = (1, 4 * col, Y_LOOSE_LAND[row + 1], room, 0, 0, row)
        nxt.mob_source[i, free[0]] = cell
        offset_next[i, free[0]] = (0, 0)

    def change_rooms(self, state, nxt):
        """exit_room (the guard follows the kid or is stored), enter_guard for the new room, check_guard_fallout."""
        for i in range(len(state)):
            room, new_room = int(state.room[i]), int(nxt.room[i])
            slots = nxt.guard_slots[i]
            guard = nxt.guard_char(i)
            if room != new_room:
                direction = None
                for d in range(4):
                    if int(self.level.roomlinks[room - 1][d]) == new_room:
                        direction = d
                followed = False
                if guard["direction"] != rules.DIR_NONE and guard["room"] == room and direction is not None:
                    if rules.guard_follows(guard, new_room, direction, slots):
                        guard = rules.follow_guard(guard, new_room, direction, self.level.roomlinks, slots)
                        followed = True
                    else:
                        guard = rules.leave_guard(guard, slots)
                        nxt.set_guard_value(i, "guardhp_curr", 0)
                    nxt.set_guard_char(i, guard)
                if not followed:
                    new_guard, info = rules.enter_guard(new_room, slots, self.enter_table,
                                                        self.kid_char(nxt.kid[i], new_room))
                    if new_guard is not None:
                        nxt.set_guard_char(i, new_guard)
                        nxt.set_guard_value(i, "guard_skill", info["skill"])
                        nxt.set_guard_value(i, "curr_guard_color", info["color"])
                        nxt.set_guard_value(i, "guardhp_curr", info["hp"])
                        if info["hp_max"] is not None:
                            nxt.set_guard_value(i, "guardhp_max", info["hp_max"])
                            nxt.set_guard_value(i, "guard_refrac", info["refrac"])
                            nxt.set_guard_value(i, "justblocked", info["justblocked"])
                        if info["reset_notice"]:
                            nxt.kid[i, self.col["is_guard_notice"]] = 0
            guard = nxt.guard_char(i)
            if rules.guard_falls_out(guard):
                slots.set("tile", int(nxt.room[i]), 0xFF)
                guard["direction"] = rules.DIR_NONE
                nxt.set_guard_char(i, guard)
                nxt.set_guard_value(i, "guardhp_curr", 0)

    def freeze_dead(self, state, nxt):
        dead = self.dead(state)
        if not dead.any():
            return
        for name in State.ARRAYS:
            getattr(nxt, name)[dead] = getattr(state, name)[dead]
        for i in np.flatnonzero(dead):
            nxt.guard_slots[i] = state.guard_slots[i].copy()


def load_dynamics(path, device="cuda"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    level = Level(checkpoint["level0"], Area(checkpoint["area"]["rows"], checkpoint["area"]["cols"]))
    network = DynamicsNetwork(checkpoint["sizes"], checkpoint["guard_sizes"], **checkpoint["arch"])
    network.load_state_dict(checkpoint["model"])
    network.to(device).eval()
    tables = checkpoint["guard_tables"]
    return Dynamics(network, Vocabs(checkpoint["vocabs"], checkpoint["guard_vocabs"]), level,
                    checkpoint["kid_columns"], checkpoint["extra"], checkpoint["mod_kinds"],
                    FlameTable(checkpoint["flame_counts"], level.torch_cells),
                    rules.ReactionTable(tables["reactions"]), rules.EnterTable(tables["enter"]), device)
