"""A U-Net conditioned on a vector through adaptive group norm.

It runs on 2x2 pixel blocks folded into channels (pixel unshuffle), so the image keeps its native resolution while
the network does a quarter of the work.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def groups(channels):
    return 32 if channels % 32 == 0 else 8


class AdaGN(nn.Module):
    def __init__(self, channels, emb):
        super().__init__()
        self.norm = nn.GroupNorm(groups(channels), channels, affine=False)
        self.proj = nn.Linear(emb, 2 * channels)

    def forward(self, x, e):
        scale, shift = self.proj(e)[:, :, None, None].chunk(2, 1)
        return self.norm(x) * (1 + scale) + shift


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb):
        super().__init__()
        self.n1 = AdaGN(cin, emb)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = AdaGN(cout, emb)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x, e)))
        h = self.c2(F.silu(self.n2(h, e)))
        return self.skip(x) + h


class UNet(nn.Module):
    def __init__(self, in_channels, cond_dim, channels=(64, 128, 256, 256), blocks=2, emb=256, patch=2):
        super().__init__()
        self.in_channels = in_channels
        self.patch = patch
        self.act = nn.Sequential(nn.Linear(cond_dim, emb), nn.SiLU(), nn.Linear(emb, emb), nn.SiLU())
        self.stem = nn.Conv2d(in_channels * patch ** 2, channels[0], 3, padding=1)

        self.down = nn.ModuleList()
        self.pool = nn.ModuleList()
        c = channels[0]
        skips = []
        for i, ch in enumerate(channels):
            level = nn.ModuleList()
            for _ in range(blocks):
                level.append(ResBlock(c, ch, emb))
                c = ch
            self.down.append(level)
            skips.append(c)
            self.pool.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(channels) - 1 else nn.Identity())

        self.mid = nn.ModuleList([ResBlock(c, c, emb), ResBlock(c, c, emb)])

        self.up = nn.ModuleList()
        self.upconv = nn.ModuleList()
        for i, ch in reversed(list(enumerate(channels))):
            level = nn.ModuleList()
            for j in range(blocks):
                level.append(ResBlock(c + skips[i] if j == 0 else c, ch, emb))
                c = ch
            self.up.append(level)
            self.upconv.append(nn.Conv2d(c, c, 3, padding=1) if i > 0 else nn.Identity())

        self.out_norm = nn.GroupNorm(groups(c), c)
        self.out = nn.Conv2d(c, 3 * patch ** 2, 3, padding=1)

    def forward(self, image, cond):
        """image (B, in_channels, H, W), cond (B, cond_dim) -> (B, 3, H, W)."""
        e = self.act(cond)
        x = self.stem(F.pixel_unshuffle(image, self.patch))

        skips = []
        for level, pool in zip(self.down, self.pool):
            for block in level:
                x = block(x, e)
            skips.append(x)
            x = pool(x)

        for block in self.mid:
            x = block(x, e)

        for level, upconv in zip(self.up, self.upconv):
            skip = skips.pop()
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], 1)
            for block in level:
                x = block(x, e)
            x = upconv(x)

        return F.pixel_shuffle(self.out(F.silu(self.out_norm(x))), self.patch)
