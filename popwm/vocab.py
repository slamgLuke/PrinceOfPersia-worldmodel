"""Every network input and output is a small set of integers. A Vocab maps a field's values to class indices."""
from __future__ import annotations

import numpy as np


class Vocab:
    """Index 0 is for values the training data never had; the networks never predict it."""

    def __init__(self, values):
        self.values = np.array(values, np.int64)

    def __len__(self):
        return len(self.values) + 1

    def encode(self, values):
        values = np.asarray(values, np.int64)
        position = np.clip(np.searchsorted(self.values, values), 0, len(self.values) - 1)
        return np.where(self.values[position] == values, position + 1, 0)

    def decode(self, indices):
        indices = np.asarray(indices)
        if (indices == 0).any():
            raise ValueError("index 0 stands for an unknown value and cannot be decoded")
        return self.values[indices - 1]


def vocab_list(stored):
    return [Vocab(values) for values in stored]


def encode_fields(vocabs, raw):
    """raw (..., F) -> class indices (..., F), with one vocab per field on the last axis."""
    out = np.zeros(raw.shape, np.int64)
    for k, vocab in enumerate(vocabs):
        out[..., k] = vocab.encode(raw[..., k])
    return out


def decode_fields(vocabs, indices):
    out = np.zeros(indices.shape, np.int64)
    for k, vocab in enumerate(vocabs):
        out[..., k] = vocab.decode(indices[..., k])
    return out
