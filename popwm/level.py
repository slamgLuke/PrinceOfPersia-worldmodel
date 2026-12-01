"""Level geometry, as the engine holds it in memory (SDLPoP's 2305-byte level_type).

Positions are (room, row, col) with rooms numbered from 1; room 0 means outside the level. A room is 3 rows of
10 tiles. The models see the tiles around the kid's current room (the "area"), in room-relative rows and columns.
"""
from __future__ import annotations

import numpy as np

ROOM_ROWS = 3
ROOM_COLS = 10
N_ROOMS = 24
TILES_PER_ROOM = ROOM_ROWS * ROOM_COLS

LEVEL_FG_OFFSET = 0
LEVEL_BG_OFFSET = 720
DOORLINKS1_OFFSET = 1440
DOORLINKS2_OFFSET = 1696
ROOMLINKS_OFFSET = 1952
GUARDS_OFFSET = 2119

TILE_TYPE_MASK = 0x1F
TILE_EMPTY = 0
TILE_SPIKES = 2
TILE_GATE = 4
TILE_CLOSER_PLATE = 6
TILE_POTION = 10
TILE_LOOSE_FLOOR = 11
TILE_OPENER_PLATE = 15
TILE_LEVEL_DOOR = 16
TILE_CHOMPER = 18
TILE_WALL = 20
TILE_SWORD = 22
TORCH_TYPES = (19, 30)
PLATE_TYPES = (TILE_CLOSER_PLATE, TILE_OPENER_PLATE)
NOT_FLOOR_TYPES = (0, 9, 12, 20, 26, 27, 28, 29)
# Tiles the game changes during play. Torches are left out: their flames are sampled from a table.
MUTABLE_TYPES = (2, 4, 6, 10, 11, 15, 16, 18, 22)

NOT_APPLICABLE = -1

ROOM_SAME, ROOM_LEFT, ROOM_RIGHT, ROOM_UP, ROOM_DOWN, ROOM_OTHER, ROOM_OUTSIDE = range(7)

MOVE_NONE, MOVE_LEFT, MOVE_RIGHT, MOVE_UP, MOVE_DOWN = range(5)
LINK_OF_MOVE = {MOVE_LEFT: 0, MOVE_RIGHT: 1, MOVE_UP: 2, MOVE_DOWN: 3}

# Kid.x and Kid.y jump by a room's size when the kid changes rooms.
ROOM_WIDTH_X = 140
ROOM_HEIGHT_Y = 189


def find_room_of_tile(roomlinks, room, row, col):
    """The engine's find_room_of_tile (FIX_CORNER_GRAB build): rows are resolved before columns."""
    while True:
        if row < 0:
            row += ROOM_ROWS
            if room:
                room = int(roomlinks[room - 1][2])
        elif col < 0:
            col += ROOM_COLS
            if room:
                room = int(roomlinks[room - 1][0])
        elif col >= ROOM_COLS:
            col -= ROOM_COLS
            if room:
                room = int(roomlinks[room - 1][1])
        elif row >= ROOM_ROWS:
            row -= ROOM_ROWS
            if room:
                room = int(roomlinks[room - 1][3])
        else:
            return room, row, col


def relative_room(roomlinks, room, other):
    if other == room:
        return ROOM_SAME
    left, right, up, down = roomlinks[room - 1]
    if other == left:
        return ROOM_LEFT
    if other == right:
        return ROOM_RIGHT
    if other == up:
        return ROOM_UP
    if other == down:
        return ROOM_DOWN
    return ROOM_OTHER


def tile_is_floor(tile_type):
    return tile_type not in NOT_FLOOR_TYPES


def wrapped_position(x, y, dx, dy, move):
    """Position after moving (dx, dy), in the coordinates of the room the kid is in after `move`."""
    move = np.asarray(move)
    x_next = np.asarray(x) + dx - np.where(move == MOVE_RIGHT, ROOM_WIDTH_X, 0) + np.where(move == MOVE_LEFT,
                                                                                            ROOM_WIDTH_X, 0)
    y_next = np.asarray(y) + dy - np.where(move == MOVE_DOWN, ROOM_HEIGHT_Y, 0) + np.where(move == MOVE_UP,
                                                                                           ROOM_HEIGHT_Y, 0)
    return x_next, y_next


def room_move_offset(move):
    """(drow, dcol) of the new room's origin, in the coordinates of the room the kid left."""
    move = np.asarray(move)
    drow = np.where(move == MOVE_DOWN, ROOM_ROWS, 0) - np.where(move == MOVE_UP, ROOM_ROWS, 0)
    dcol = np.where(move == MOVE_RIGHT, ROOM_COLS, 0) - np.where(move == MOVE_LEFT, ROOM_COLS, 0)
    return drow, dcol


class Area:
    """The room-relative rows and columns the models see around the kid's room."""

    def __init__(self, rows, cols):
        self.rows = list(rows)
        self.cols = list(cols)
        self.row0 = self.rows[0]
        self.col0 = self.cols[0]
        self.n_rows = len(self.rows)
        self.n_cols = len(self.cols)


class Level:
    """The level as it is at level start, and everything derived from it."""

    def __init__(self, level0, area: Area):
        self.level0 = np.asarray(level0, np.int64)
        self.area = area
        self.roomlinks = self.level0[ROOMLINKS_OFFSET: ROOMLINKS_OFFSET + 4 * N_ROOMS].reshape(N_ROOMS, 4)
        self.fg0 = (self.level0[LEVEL_FG_OFFSET: LEVEL_BG_OFFSET] & 0xFF).reshape(N_ROOMS, TILES_PER_ROOM)
        self.bg0 = (self.level0[LEVEL_BG_OFFSET: DOORLINKS1_OFFSET] & 0xFF).reshape(N_ROOMS, TILES_PER_ROOM)
        self.changeable = self.find_changeable_cells()
        self.torch_cells = [cell for cell in self.all_cells() if self.type0(*cell) in TORCH_TYPES]
        self.plate_cells = [cell for cell in sorted(self.changeable) if self.type0(*cell) in PLATE_TYPES]
        self.plate_index = {cell: k for k, cell in enumerate(self.plate_cells)}
        self.linked_plates = self.find_linked_plates()

        self._sources = {}
        self._slot_tiles = {}
        self._room_codes = {}
        self._area_cell_of = {}

        # Every room's area gets the same number of slots: as many as the busiest room needs.
        n_tiles = []
        n_loose = []
        for room in range(1, N_ROOMS + 1):
            tiles = self.slot_tiles(room)
            n_tiles.append(len(tiles))
            n_loose.append(sum(self.type0(*cell) == TILE_LOOSE_FLOOR for cell, _, _ in tiles))
        self.n_tile_slots = max(n_tiles)
        self.n_mob_slots = max(n_loose)
        self.n_slots = self.n_tile_slots + self.n_mob_slots

    @staticmethod
    def all_cells():
        for room in range(1, N_ROOMS + 1):
            for tile in range(TILES_PER_ROOM):
                yield room, tile // ROOM_COLS, tile % ROOM_COLS

    def type0(self, room, row, col):
        return int(self.fg0[room - 1, row * ROOM_COLS + col]) & TILE_TYPE_MASK

    def landing_cell(self, room, row, col):
        """The first floor below a loose floor, where it lands when it falls."""
        for below in range(1, 3 * ROOM_ROWS):
            target = find_room_of_tile(self.roomlinks, room, row + below, col)
            if target[0] == 0:
                return None
            if tile_is_floor(self.type0(*target)):
                return target
        return None

    def find_changeable_cells(self):
        cells = set()
        for cell in self.all_cells():
            tile_type = self.type0(*cell)
            if tile_type in MUTABLE_TYPES:
                cells.add(cell)
            if tile_type == TILE_LOOSE_FLOOR:
                landing = self.landing_cell(*cell)
                if landing is not None:
                    cells.add(landing)
        return cells

    def doorlink_targets(self, index):
        """The gates a plate with doorlink index `index` triggers (the engine's trigger_button loop)."""
        targets = []
        while True:
            link1 = int(self.level0[DOORLINKS1_OFFSET + index])
            link2 = int(self.level0[DOORLINKS2_OFFSET + index])
            tile = link1 & 0x1F
            room = ((link1 & 0x60) >> 5) + ((link2 & 0xE0) >> 3)
            targets.append((room, tile // ROOM_COLS, tile % ROOM_COLS))
            if link1 & 0x80:
                return targets
            index += 1

    def find_linked_plates(self):
        linked = {}
        for plate in self.plate_cells:
            room, row, col = plate
            doorlink = int(self.bg0[room - 1, row * ROOM_COLS + col])
            for gate in self.doorlink_targets(doorlink):
                linked.setdefault(gate, []).append(plate)
        return linked

    def room_after_move(self, room, move):
        if move == MOVE_NONE:
            return room
        return int(self.roomlinks[room - 1][LINK_OF_MOVE[move]])

    def sources(self, room):
        """(n_rows, n_cols, 2): the (room, tilepos) every area cell of `room` shows."""
        if room not in self._sources:
            sources = np.zeros((self.area.n_rows, self.area.n_cols, 2), np.int64)
            for i, row in enumerate(self.area.rows):
                for j, col in enumerate(self.area.cols):
                    src_room, src_row, src_col = find_room_of_tile(self.roomlinks, room, row, col)
                    sources[i, j] = (src_room, src_row * ROOM_COLS + src_col)
            self._sources[room] = sources
        return self._sources[room]

    def area_cell_of(self, room):
        """{level cell: (i, j) of the first area cell of `room` that shows it}."""
        if room not in self._area_cell_of:
            found = {}
            sources = self.sources(room)
            for i in range(self.area.n_rows):
                for j in range(self.area.n_cols):
                    src_room, tilepos = (int(v) for v in sources[i, j])
                    if src_room != 0:
                        found.setdefault((src_room, tilepos // ROOM_COLS, tilepos % ROOM_COLS), (i, j))
            self._area_cell_of[room] = found
        return self._area_cell_of[room]

    def slot_tiles(self, room):
        """The changeable cells inside `room`'s area: [(cell, i, j)], sorted by cell."""
        if room not in self._slot_tiles:
            found = self.area_cell_of(room)
            self._slot_tiles[room] = [(cell, *found[cell]) for cell in sorted(found) if cell in self.changeable]
        return self._slot_tiles[room]

    def room_codes(self, room):
        """(n_rows, n_cols): where every area cell of `room` is, as a ROOM_* code."""
        if room not in self._room_codes:
            sources = self.sources(room)
            codes = np.zeros(sources.shape[:2], np.int64)
            for i in range(self.area.n_rows):
                for j in range(self.area.n_cols):
                    src_room = int(sources[i, j, 0])
                    codes[i, j] = ROOM_OUTSIDE if src_room == 0 else relative_room(self.roomlinks, room, src_room)
            self._room_codes[room] = codes
        return self._room_codes[room]

    def area_tiles(self, fg, bg, rooms):
        """Tile types and modifiers of each row's area, (N, n_rows, n_cols) each. Outside the level is a wall."""
        n = len(rooms)
        types = np.full((n, self.area.n_rows, self.area.n_cols), TILE_WALL, np.int64)
        modifiers = np.zeros((n, self.area.n_rows, self.area.n_cols), np.int64)
        for room in np.unique(rooms):
            ticks = np.flatnonzero(rooms == room)
            sources = self.sources(int(room))
            for i in range(self.area.n_rows):
                for j in range(self.area.n_cols):
                    src_room, tilepos = (int(v) for v in sources[i, j])
                    if src_room == 0:
                        continue
                    types[ticks, i, j] = fg[ticks, src_room - 1, tilepos].astype(np.int64) & TILE_TYPE_MASK
                    modifiers[ticks, i, j] = bg[ticks, src_room - 1, tilepos]
        return types, modifiers

    def area_trobs(self, trob, rooms, outside):
        """Trob code of every area cell, (N, n_rows, n_cols); `outside` for cells outside the level."""
        n = len(rooms)
        out = np.full((n, self.area.n_rows, self.area.n_cols), outside, np.int64)
        for room in np.unique(rooms):
            ticks = np.flatnonzero(rooms == room)
            sources = self.sources(int(room))
            for i in range(self.area.n_rows):
                for j in range(self.area.n_cols):
                    src_room, tilepos = (int(v) for v in sources[i, j])
                    if src_room != 0:
                        out[ticks, i, j] = trob[ticks, src_room - 1, tilepos]
        return out

    def tile_slot_values(self, fg, bg, rooms):
        """Type and modifier of each row's tile slots, (N, n_tile_slots) each. Padding slots are NOT_APPLICABLE."""
        n = len(rooms)
        types = np.full((n, self.n_tile_slots), NOT_APPLICABLE, np.int64)
        modifiers = np.full((n, self.n_tile_slots), NOT_APPLICABLE, np.int64)
        for room in np.unique(rooms):
            ticks = np.flatnonzero(rooms == room)
            for s, ((tile_room, row, col), _, _) in enumerate(self.slot_tiles(int(room))):
                tilepos = row * ROOM_COLS + col
                types[ticks, s] = fg[ticks, tile_room - 1, tilepos].astype(np.int64) & TILE_TYPE_MASK
                modifiers[ticks, s] = bg[ticks, tile_room - 1, tilepos]
        return types, modifiers
