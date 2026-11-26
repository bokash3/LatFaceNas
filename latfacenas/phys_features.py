"""Physically-motivated latency features: per-stage compute + per-stage block count.

Rationale: measured latency decomposes as (compute time) + (per-block launch/dispatch
overhead). MACs alone captures only the first term, which is why it mis-ranks on
launch-bound backends. Splitting per stage lets each stage carry its own compute rate
and its own launch cost, because spatial resolution and channel width differ per stage.

Fitted with non-negative least squares, so every coefficient is >= 0: adding a block can
never reduce predicted latency, and no architecture can be predicted faster than zero.
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np
from latfacenas.search_space import SpaceConfig

PHYS_FEATURE_NAMES: List[str] = (
    [f"blocks_s{i}" for i in range(5)] + [f"macs_s{i}_M" for i in range(5)]
)


def arch_phys_features(arch: Dict, cfg: SpaceConfig = SpaceConfig(), img: int = 112) -> np.ndarray:
    """Return [blocks_s0..s4, macs_s0..s4] — 10 physically-grounded features.

    The MAC accumulation mirrors ``latfacenas.macs.subnet_macs`` block-for-block so the
    per-stage parts sum (plus the fixed stem/head) to the same total.
    """
    h = img // 2                                    # after stem stride 2
    blocks = np.zeros(5)
    macs_s = np.zeros(5)
    for si, (in_c, out_c, stride, _max_d) in enumerate(cfg.stages):
        depth = arch["depths"][si]
        blocks[si] = depth
        for bi in range(depth):
            bin_c = in_c if bi == 0 else out_c
            bstride = stride if bi == 0 else 1
            t = arch["t"][si][bi]
            k = arch["k"][si][bi]
            hidden = bin_c * t
            h_out = h // bstride if bi == 0 else h
            macs_s[si] += bin_c * hidden * h * h                      # expand 1x1
            macs_s[si] += hidden * k * k * h_out * h_out              # depthwise kxk
            macs_s[si] += hidden * out_c * h_out * h_out              # project 1x1
            h = h_out
    return np.concatenate([blocks, macs_s / 1e6])
