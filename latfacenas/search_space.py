"""
search_space.py  (Stage 7 — the NAS search space)
=================================================
Turns the fixed MobileFaceNet baseline into a SEARCH SPACE: each bottleneck block
can take different expansion ratios / kernel sizes, and each stage can use a
different depth (number of repeats). A specific choice for every block = one
candidate architecture (a "subnet").

This is the Stage-7 deliverable. Stage 8 will train a weight-sharing supernet over
this space; Stage 9 will search it per device against your measured-latency tables.

Design (matches the baseline so comparisons are fair):
  - Same overall structure as model.MobileFaceNet (stem -> 5 stages -> head).
  - Searchable per block:  expansion t in {2,4,6},  kernel k in {3,5,7}
  - Searchable per stage:  depth (repeats) up to the baseline maximum
  - Fixed:                 ArcFace head, 112x112 input, channel layout

A subnet is described by an "arch dict":
    {"depths": [d0..d4], "t": [[...],...per stage], "k": [[...],...per stage]}

Usage:
    python search_space.py          # self-test: space size + sample + run a subnet
"""

from __future__ import annotations
import random
from dataclasses import dataclass, field
from typing import List, Dict

import torch
import torch.nn as nn

from latfacenas.model import ConvBlock, LinearBlock   # reuse the baseline's building blocks


# --------------------------------------------------------------------------- #
# Search-space definition                                                     #
# --------------------------------------------------------------------------- #
@dataclass
class SpaceConfig:
    # per-stage: (in_c, out_c, stride, max_depth)  -- mirrors the baseline stages
    stages: List[tuple] = field(default_factory=lambda: [
        (64, 64, 2, 5),    # stage 0
        (64, 128, 2, 2),   # stage 1
        (128, 128, 1, 6),  # stage 2
        (128, 128, 2, 2),  # stage 3
        (128, 128, 1, 2),  # stage 4
    ])
    expansions: tuple = (2, 4, 6)          # searchable t
    kernels: tuple = (3, 5, 7)             # searchable k
    min_depth: int = 1
    embedding_size: int = 512


# --------------------------------------------------------------------------- #
# Elastic bottleneck: supports the largest options, masks down at run time     #
# --------------------------------------------------------------------------- #
class SearchableBottleneck(nn.Module):
    """
    Inverted residual whose expansion and kernel are chosen per forward pass.
    Built at the MAX expansion / MAX kernel; a subnet uses a slice of the channels
    and a centered slice of the kernel — the weight-sharing trick behind one supernet.
    """
    def __init__(self, in_c, out_c, stride, max_t, kernels):
        super().__init__()
        self.in_c, self.out_c, self.stride = in_c, out_c, stride
        self.max_t = max_t
        self.kernels = sorted(kernels)
        self.max_k = max(kernels)
        self.use_res = (stride == 1 and in_c == out_c)
        max_hidden = in_c * max_t

        # expand (1x1) built at max hidden width
        self.expand = ConvBlock(in_c, max_hidden, k=1)
        # depthwise built at max kernel; smaller kernels use a centered crop
        pad = self.max_k // 2
        self.dw = ConvBlock(max_hidden, max_hidden, k=self.max_k, s=stride, p=pad,
                            groups=max_hidden)
        # project (1x1 linear)
        self.project = LinearBlock(max_hidden, out_c, k=1)

    def forward(self, x, t: int, k: int):
        hidden = self.in_c * t
        # --- expand: use first `hidden` output channels ---
        w = self.expand.conv.weight[:hidden]
        y = nn.functional.conv2d(x, w, None)
        y = nn.functional.batch_norm(
            y, self.expand.bn.running_mean[:hidden], self.expand.bn.running_var[:hidden],
            self.expand.bn.weight[:hidden], self.expand.bn.bias[:hidden],
            self.training, 0.1, 1e-5)
        y = nn.functional.prelu(y, self.expand.prelu.weight[:hidden])

        # --- depthwise with centered kernel crop k<=max_k, first `hidden` groups ---
        ks = self.dw.conv.weight[:hidden]                       # [hidden,1,max_k,max_k]
        if k < self.max_k:
            off = (self.max_k - k) // 2
            ks = ks[:, :, off:off + k, off:off + k]
        pad = k // 2
        y = nn.functional.conv2d(y, ks, None, stride=self.stride, padding=pad, groups=hidden)
        y = nn.functional.batch_norm(
            y, self.dw.bn.running_mean[:hidden], self.dw.bn.running_var[:hidden],
            self.dw.bn.weight[:hidden], self.dw.bn.bias[:hidden],
            self.training, 0.1, 1e-5)
        y = nn.functional.prelu(y, self.dw.prelu.weight[:hidden])

        # --- project: use first `hidden` input channels ---
        pw = self.project.conv.weight[:, :hidden]
        y = nn.functional.conv2d(y, pw, None)
        y = nn.functional.batch_norm(
            y, self.project.bn.running_mean, self.project.bn.running_var,
            self.project.bn.weight, self.project.bn.bias, self.training, 0.1, 1e-5)

        return x + y if self.use_res else y


# --------------------------------------------------------------------------- #
# The supernet: holds every block; a subnet is selected by an arch dict        #
# --------------------------------------------------------------------------- #
class SuperNet(nn.Module):
    def __init__(self, cfg: SpaceConfig = SpaceConfig()):
        super().__init__()
        self.cfg = cfg
        self.stem = ConvBlock(3, 64, k=3, s=2, p=1)
        self.stem_dw = ConvBlock(64, 64, k=3, s=1, p=1, groups=64)

        self.stage_blocks = nn.ModuleList()
        for (in_c, out_c, stride, max_depth) in cfg.stages:
            blocks = nn.ModuleList()
            for d in range(max_depth):
                bin_c = in_c if d == 0 else out_c
                bstride = stride if d == 0 else 1
                blocks.append(SearchableBottleneck(bin_c, out_c, bstride,
                                                   max(cfg.expansions), cfg.kernels))
            self.stage_blocks.append(blocks)

        self.conv2 = ConvBlock(128, 512, k=1)
        self.gdconv = LinearBlock(512, 512, k=7, s=1, p=0, groups=512)
        self.conv3 = LinearBlock(512, cfg.embedding_size, k=1)
        self.bn = nn.BatchNorm1d(cfg.embedding_size)

    # ---- sample a random architecture from the space ----
    def sample_arch(self, rng: random.Random | None = None) -> Dict:
        r = rng or random
        depths, ts, ks = [], [], []
        for (_, _, _, max_depth) in self.cfg.stages:
            d = r.randint(self.cfg.min_depth, max_depth)
            depths.append(d)
            ts.append([r.choice(self.cfg.expansions) for _ in range(d)])
            ks.append([r.choice(self.cfg.kernels) for _ in range(d)])
        return {"depths": depths, "t": ts, "k": ks}

    # ---- the largest / smallest corners (useful for sandwich training) ----
    def max_arch(self) -> Dict:
        d = [s[3] for s in self.cfg.stages]
        return {"depths": d,
                "t": [[max(self.cfg.expansions)] * di for di in d],
                "k": [[max(self.cfg.kernels)] * di for di in d]}

    def min_arch(self) -> Dict:
        d = [self.cfg.min_depth] * len(self.cfg.stages)
        return {"depths": d,
                "t": [[min(self.cfg.expansions)] * di for di in d],
                "k": [[min(self.cfg.kernels)] * di for di in d]}

    def forward(self, x, arch: Dict):
        x = self.stem(x)
        x = self.stem_dw(x)
        for si, blocks in enumerate(self.stage_blocks):
            depth = arch["depths"][si]
            for bi in range(depth):
                x = blocks[bi](x, arch["t"][si][bi], arch["k"][si][bi])
        x = self.conv2(x)
        x = self.gdconv(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = self.bn(x)
        return x


def space_size(cfg: SpaceConfig = SpaceConfig()) -> int:
    """Total number of distinct architectures in the space."""
    total = 1
    n_t, n_k = len(cfg.expansions), len(cfg.kernels)
    for (_, _, _, max_depth) in cfg.stages:
        stage_count = 0
        for d in range(cfg.min_depth, max_depth + 1):
            stage_count += (n_t * n_k) ** d      # t and k choices per block, d blocks
        total *= stage_count
    return total


if __name__ == "__main__":
    cfg = SpaceConfig()
    net = SuperNet(cfg)
    n_params = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"[i] supernet params (max): {n_params:.2f} M")
    print(f"[i] search space size    : ~{space_size(cfg):.3e} architectures")

    x = torch.randn(2, 3, 112, 112)
    rng = random.Random(0)
    for name, arch in [("max", net.max_arch()), ("min", net.min_arch()),
                       ("random", net.sample_arch(rng))]:
        net.eval()
        with torch.no_grad():
            y = net(x, arch)
        nblocks = sum(arch["depths"])
        print(f"[ok] {name:<7} subnet: depths={arch['depths']} "
              f"({nblocks} blocks) -> embedding {tuple(y.shape)}")
    print("[ok] search space works: subnets of different sizes all run.")
