"""The renderer: draws a 320x200 game frame from a State.

The image the U-Net starts from has, at every pixel, the tile of the cell the pixel is in and the tile of the cell
to its left (the game draws parts of a tile into the next column), plus a Gaussian blob at the kid's and at the
guard's position. The animation fields of both characters and every tile and piece slot condition every block.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from popwm.guard import CHAR_FIELDS, CHARID_KID
from popwm.level import NOT_APPLICABLE, Area, Level, relative_room
from popwm.sprites import SCREEN_H, SCREEN_W, screen_x
from popwm.state import GUARD_STATE, MOB_FIELDS, MOB_PRESENT
from popwm.unet import UNet
from popwm.vocab import Vocab

CELL_W = 32
CELL_H = 63
ROOM_TOP_Y = 3
RASTER_ROWS = list(range(-1, 4))     # the bottom row of the room above, the room's 3 rows, the room below
RASTER_COLS = list(range(-1, 10))    # the left neighbour's last column and the room's 10 columns
BLOB_SIGMA = 2.0
ABSENT_XY = -1000.0                  # a missing guard's blob is far off screen
ABSENT = -1

KIND_EMPTY, KIND_TILE, KIND_MOB, KIND_FREE_MOB = range(4)
SLOT_CATEGORICAL = ["kind", "row", "col", "tile_type", "tile_mod", "mob_xh", "mob_room", "mob_row", "mob_type"]
SLOT_NUMERIC = {"mob_y": 200.0, "mob_speed": 33.0}

GUARD_SPRITE_FIELDS = ["direction", "frame", "curr_seq", "action", "charid", "sword", "alive"]


def pixel_index_maps():
    """For every screen pixel: its raster row, its raster column and the column to its left."""
    ys = np.arange(SCREEN_H)
    rows = np.minimum(np.where(ys < ROOM_TOP_Y, -1, (ys - ROOM_TOP_Y) // CELL_H), 3)
    cols = np.arange(SCREEN_W) // CELL_W
    return rows - RASTER_ROWS[0], cols - RASTER_COLS[0], cols - 1 - RASTER_COLS[0]


def blob(xy, sigma=BLOB_SIGMA):
    """(B, 2) screen positions -> (B, 1, H, W) Gaussians in [-1, 1]."""
    ys = torch.arange(SCREEN_H, device=xy.device, dtype=torch.float32)[None, :, None]
    xs = torch.arange(SCREEN_W, device=xy.device, dtype=torch.float32)[None, None, :]
    g = torch.exp(-((xs - xy[:, 0, None, None]) ** 2 + (ys - xy[:, 1, None, None]) ** 2) / (2 * sigma ** 2))
    return (2 * g - 1)[:, None]


class SlotEncoder(nn.Module):
    """One encoder shared by every tile and piece slot."""

    def __init__(self, slot_sizes, n_numeric, emb=16, out=64):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(n, emb) for n in slot_sizes)
        self.mlp = nn.Sequential(nn.Linear(emb * len(slot_sizes) + n_numeric, out), nn.SiLU(), nn.Linear(out, out),
                                 nn.SiLU())

    def forward(self, slot_cat, slot_num):
        parts = [emb(slot_cat[:, :, i]) for i, emb in enumerate(self.embs)]
        return self.mlp(torch.cat(parts + [slot_num], -1))


class RendererNetwork(nn.Module):
    def __init__(self, sizes, n_slots, extra_sizes, mod_emb, emb=32, slot_dim=64):
        super().__init__()
        self.kid_embs = nn.ModuleList(nn.Embedding(n, emb) for n in sizes["kid"])
        self.extra_embs = nn.ModuleList(nn.Embedding(n, emb) for n in extra_sizes)
        self.slots = SlotEncoder(sizes["slot"], sizes["n_slot_numeric"], out=slot_dim)
        self.n_tile_types = sizes["tile_type"]
        self.mod_embedding = nn.Embedding(sizes["tile_mod"], mod_emb)

        row_index, col_index, left_col_index = pixel_index_maps()
        self.register_buffer("row_index", torch.from_numpy(row_index).long(), persistent=False)
        self.register_buffer("this_col_index", torch.from_numpy(col_index).long(), persistent=False)
        self.register_buffer("left_col_index", torch.from_numpy(left_col_index).long(), persistent=False)

        # per cell: tile type one-hot, modifier embedding, raw modifier byte; for the cell and its left neighbour
        cell_channels = self.n_tile_types + mod_emb + 1
        in_channels = 2 + 2 * cell_channels
        cond_dim = emb * len(sizes["kid"]) + slot_dim * n_slots + emb * len(extra_sizes)
        self.unet = UNet(in_channels, cond_dim)

    def raster(self, tile_type, tile_mod, tile_mod_value):
        """(B, rows, cols) cells -> (B, channels, H, W)."""
        cells = torch.cat([F.one_hot(tile_type, self.n_tile_types).float(), self.mod_embedding(tile_mod),
                           tile_mod_value.float()[..., None]], -1)
        by_row = cells[:, self.row_index]
        this_tile = by_row[:, :, self.this_col_index]
        left_tile = by_row[:, :, self.left_col_index]
        return torch.cat([this_tile, left_tile], -1).permute(0, 3, 1, 2)

    def forward(self, x):
        batch = x["xy"].shape[0]
        parts = [emb(x["kid_cat"][:, i]) for i, emb in enumerate(self.kid_embs)]
        parts.append(self.slots(x["slot_cat"], x["slot_num"]).reshape(batch, -1))
        parts += [emb(x["extra_cat"][:, i]) for i, emb in enumerate(self.extra_embs)]
        image = torch.cat([blob(x["xy"]), blob(x["guard_xy"]),
                           self.raster(x["raster_type"], x["raster_mod"], x["raster_mod_value"])], 1)
        return self.unet(image, torch.cat(parts, 1))


def slot_fields(level: Level, fg, bg, rooms, mobs):
    """Every slot's fields: tile slots first, then piece slots; NOT_APPLICABLE where a field does not apply."""
    n = len(rooms)
    names = SLOT_CATEGORICAL + list(SLOT_NUMERIC)
    out = {name: np.full((n, level.n_slots), NOT_APPLICABLE, np.int64) for name in names}
    out["kind"][:] = KIND_EMPTY
    for room in np.unique(rooms):
        ticks = np.flatnonzero(rooms == room)
        for s, (_, i, j) in enumerate(level.slot_tiles(int(room))):
            out["kind"][ticks, s] = KIND_TILE
            out["row"][ticks, s] = level.area.rows[i]
            out["col"][ticks, s] = level.area.cols[j]
    tile_type, tile_mod = level.tile_slot_values(fg, bg, rooms)
    out["tile_type"][:, :level.n_tile_slots] = tile_type
    out["tile_mod"][:, :level.n_tile_slots] = tile_mod

    for m in range(level.n_mob_slots):
        s = level.n_tile_slots + m
        present = mobs[:, m, MOB_PRESENT] == 1
        out["kind"][:, s] = np.where(present, KIND_MOB, KIND_FREE_MOB)
        for k, field in enumerate(MOB_FIELDS):
            values = mobs[:, m, 1 + k]
            if field == "room":
                coded = np.full(n, NOT_APPLICABLE, np.int64)
                for t in np.flatnonzero(present):
                    coded[t] = relative_room(level.roomlinks, int(rooms[t]), int(values[t]))
                values = coded
            out[f"mob_{field}"][:, s] = np.where(present, values, NOT_APPLICABLE)
    return out


def scaled(values, scale):
    values = np.asarray(values, np.float32)
    return np.where(values == NOT_APPLICABLE, 0.0, values / scale).astype(np.float32)


class Renderer:
    def __init__(self, network, level: Level, vocabs, kid_fields, extra_vocabs, device):
        self.network = network
        self.level = level
        self.vocabs = vocabs
        self.kid_fields = kid_fields
        self.extra_vocabs = extra_vocabs
        self.device = device

    def slot_vocab(self, name):
        return self.vocabs[name] if name in ("tile_type", "tile_mod") else self.vocabs[f"slot:{name}"]

    def guard_inputs(self, state, kid_columns):
        """The guard's sprite fields (ABSENT when he is not in the kid's room), both characters' hit points and
        swords, and the guard's screen position."""
        guard = {field: state.guard[:, k] for k, field in enumerate(CHAR_FIELDS)}
        here = (guard["room"] == state.room) & (guard["room"] > 0)
        values = [here.astype(np.int64)]
        values += [np.where(here, guard[field], ABSENT) for field in GUARD_SPRITE_FIELDS]
        values += [state.guard_state[:, GUARD_STATE.index(name)] for name in
                   ("guardhp_curr", "guardhp_max", "curr_guard_color")]
        no_flash = np.zeros(len(state), np.int64)
        values += [no_flash, no_flash]
        values += [state.kid[:, kid_columns.index("Kid.sword")], state.kid[:, kid_columns.index("Kid.alive")]]
        values.append(np.full(len(state), CHARID_KID, np.int64))
        extra = np.stack([vocab.encode(v) for vocab, v in zip(self.extra_vocabs, values)], 1)
        guard_x = np.where(here, screen_x(guard["x"]), ABSENT_XY)
        guard_y = np.where(here, guard["y"].astype(np.float32), ABSENT_XY)
        return extra, np.stack([guard_x, guard_y], 1).astype(np.float32)

    @torch.no_grad()
    def render(self, state, kid_columns):
        """-> (N, 200, 320, 3) uint8 frames."""
        level = self.level
        kid_cat = np.stack([self.vocabs[f"kid:{name}"].encode(state.kid[:, kid_columns.index(name)])
                            for name in self.kid_fields], 1)
        slots = slot_fields(level, state.fg, state.bg, state.room, state.mobs)
        slot_cat = np.stack([self.slot_vocab(name).encode(slots[name]) for name in SLOT_CATEGORICAL], -1)
        slot_num = np.stack([scaled(slots[name], scale) for name, scale in SLOT_NUMERIC.items()], -1)

        types, modifiers = level.area_tiles(state.fg, state.bg, state.room)
        rows = [r - level.area.row0 for r in RASTER_ROWS]
        cols = [c - level.area.col0 for c in RASTER_COLS]
        cell_types = types[:, rows][:, :, cols]
        cell_modifiers = modifiers[:, rows][:, :, cols]

        kid_x = screen_x(state.kid[:, kid_columns.index("Kid.x")])
        kid_y = state.kid[:, kid_columns.index("Kid.y")].astype(np.float32)
        extra_cat, guard_xy = self.guard_inputs(state, kid_columns)
        inputs = dict(kid_cat=kid_cat, slot_cat=slot_cat, slot_num=slot_num,
                      raster_type=self.vocabs["tile_type"].encode(cell_types),
                      raster_mod=self.vocabs["tile_mod"].encode(cell_modifiers),
                      raster_mod_value=cell_modifiers.astype(np.float32) / 255,
                      xy=np.stack([kid_x, kid_y], 1).astype(np.float32), extra_cat=extra_cat, guard_xy=guard_xy)
        inputs = {name: torch.from_numpy(np.ascontiguousarray(value)).to(self.device)
                  for name, value in inputs.items()}
        with torch.autocast("cuda", torch.bfloat16):
            image = self.network(inputs)
        image = ((image.float().clamp(-1, 1) + 1) * 127.5).round().byte()
        return image.permute(0, 2, 3, 1).cpu().numpy()


def load_renderer(path, device="cuda"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    level = Level(checkpoint["level0"], Area(checkpoint["area"]["rows"], checkpoint["area"]["cols"]))
    vocabs = {name: Vocab(values) for name, values in checkpoint["io"]["vocabs"].items()}
    extra_vocabs = [Vocab(values) for values in checkpoint["extra"]["vocab_values"]]
    network = RendererNetwork(checkpoint["sizes"], level.n_slots, checkpoint["extra_sizes"],
                              checkpoint["arch"]["mod_emb"])
    network.load_state_dict(checkpoint["model"])
    network.to(device).eval()
    return Renderer(network, level, vocabs, checkpoint["spec"]["kid_categorical"], extra_vocabs, device)
