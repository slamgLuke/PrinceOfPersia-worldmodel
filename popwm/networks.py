"""The dynamics network: one head for the kid, one network per tile kind, one for falling pieces, and the guard's
policy and dynamics heads. Every input field is embedded; every output is a classification over a Vocab."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from popwm.features import CONTROL_CLASSES, KIND_NAMES

N_BUTTON_MASKS = 32
N_WINDOW_CELLS = 15


class FieldEmbedding(nn.Module):
    """One embedding table per field; the field vectors are concatenated."""

    def __init__(self, sizes, dim):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(n, dim) for n in sizes)
        self.out_dim = dim * len(sizes)

    def forward(self, x):
        return torch.cat([table(x[..., k]) for k, table in enumerate(self.tables)], -1)


class ResidualMLP(nn.Module):
    def __init__(self, n_in, hidden, blocks, dropout):
        super().__init__()
        self.inp = nn.Linear(n_in, hidden)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
                          nn.Linear(hidden, hidden))
            for _ in range(blocks))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = h + block(h)
        return F.silu(self.norm(h))


class SetEncoder(nn.Module):
    """Sum of MLP(item) over the present items of a set."""

    def __init__(self, sizes, emb, out):
        super().__init__()
        self.fields = FieldEmbedding(sizes, emb)
        self.mlp = nn.Sequential(nn.Linear(self.fields.out_dim, out), nn.SiLU(), nn.Linear(out, out), nn.SiLU())

    def forward(self, x, mask):
        return (self.mlp(self.fields(x)) * mask[..., None].float()).sum(1)


class ObjectHead(nn.Module):
    def __init__(self, sizes, dropout, emb=16, set_dim=64, hidden=256, blocks=2):
        super().__init__()
        self.own = FieldEmbedding(sizes["own"], emb)
        self.kid = FieldEmbedding(sizes["obj_kid"], emb)
        self.pieces = SetEncoder(sizes["piece_ctx"], 8, set_dim)
        self.plates = SetEncoder(sizes["plate_ctx"], 8, set_dim)
        self.trunk = ResidualMLP(self.own.out_dim + self.kid.out_dim + 2 * set_dim, hidden, blocks, dropout)
        self.heads = nn.ModuleList(nn.Linear(hidden, n) for n in sizes["obj_out"])

    def forward(self, own, kid, pieces, pieces_mask, plates, plates_mask):
        h = torch.cat([self.own(own), self.kid(kid), self.pieces(pieces, pieces_mask),
                       self.plates(plates, plates_mask)], -1)
        h = self.trunk(h)
        return [head(h) for head in self.heads]


class GuardPolicy(nn.Module):
    def __init__(self, sizes, dropout, emb=16, cell_emb=8, hidden=256, blocks=2):
        super().__init__()
        self.fields = FieldEmbedding(sizes["policy"], emb)
        self.cells = FieldEmbedding(sizes["cell"], cell_emb)
        self.trunk = ResidualMLP(self.fields.out_dim + N_WINDOW_CELLS * self.cells.out_dim, hidden, blocks, dropout)
        self.head = nn.Linear(hidden, len(CONTROL_CLASSES))

    def forward(self, policy, cells):
        h = torch.cat([self.fields(policy), self.cells(cells).flatten(1)], -1)
        return self.head(self.trunk(h))


class GuardDynamics(nn.Module):
    def __init__(self, sizes, dropout, emb=32, cell_emb=8, hidden=512, blocks=3):
        super().__init__()
        self.fields = FieldEmbedding(sizes["guard"], emb)
        self.control = nn.Embedding(len(CONTROL_CLASSES), emb)
        self.cells = FieldEmbedding(sizes["cell"], cell_emb)
        n_in = self.fields.out_dim + emb + N_WINDOW_CELLS * self.cells.out_dim
        self.trunk = ResidualMLP(n_in, hidden, blocks, dropout)
        self.heads = nn.ModuleList(nn.Linear(hidden, n) for n in sizes["out"])

    def forward(self, guard, control, cells):
        h = torch.cat([self.fields(guard), self.control(control), self.cells(cells).flatten(1)], -1)
        h = self.trunk(h)
        return [head(h) for head in self.heads]


class DynamicsNetwork(nn.Module):
    def __init__(self, sizes, guard_sizes, dropout, emb=32, cell_emb=8, hidden=512, blocks=3):
        super().__init__()
        self.kid_fields = FieldEmbedding(sizes["kid"], emb)
        self.action = nn.Embedding(N_BUTTON_MASKS, emb)
        self.cell_fields = FieldEmbedding(sizes["cell"], cell_emb)
        self.scalar_fields = FieldEmbedding(sizes["scalars"], cell_emb)
        n_in = (self.kid_fields.out_dim + emb + N_WINDOW_CELLS * self.cell_fields.out_dim
                + self.scalar_fields.out_dim)
        self.kid_trunk = ResidualMLP(n_in, hidden, blocks, dropout)
        self.kid_heads = nn.ModuleList(nn.Linear(hidden, n) for n in sizes["kid_out"])

        self.objects = nn.ModuleDict({name: ObjectHead(sizes, dropout) for name in KIND_NAMES})

        self.piece_fields = FieldEmbedding(sizes["piece_in"], 16)
        self.piece_trunk = ResidualMLP(self.piece_fields.out_dim, 256, 2, dropout)
        self.piece_heads = nn.ModuleList(nn.Linear(256, n) for n in sizes["piece_out"])

        self.guard_policy = GuardPolicy(guard_sizes, dropout)
        self.guard_dynamics = GuardDynamics(guard_sizes, dropout)

    def kid_forward(self, kid, action, cells, scalars):
        h = torch.cat([self.kid_fields(kid), self.action(action), self.cell_fields(cells).flatten(1),
                       self.scalar_fields(scalars)], -1)
        h = self.kid_trunk(h)
        return [head(h) for head in self.kid_heads]

    def piece_forward(self, pieces):
        h = self.piece_trunk(self.piece_fields(pieces))
        return [head(h) for head in self.piece_heads]


def argmax_known(logits):
    """The most likely class, never index 0 (the unknown value)."""
    logits = logits.float().clone()
    logits[..., 0] = -float("inf")
    return logits.argmax(-1)
