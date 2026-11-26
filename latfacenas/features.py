"""
Hardware-aware architecture features — single source of truth.

The per-device latency predictors are *trained* on these features
(`predictors/latency_predictor.py`) and *applied* on them at search time
(`search/evo_search.py`). Defining them once here removes the former
"MUST match exactly" hazard: any drift between the training-time and search-time feature
vectors would silently corrupt every predicted ranking.
"""

from __future__ import annotations
from typing import Dict
import numpy as np

from latfacenas.search_space import SpaceConfig
from latfacenas.macs import subnet_macs

_STAGES = SpaceConfig().stages

# Order is fixed and is the schema stored in predictors.json.
FEATURE_NAMES = ["macs", "n_blocks", "sum_kernel", "sum_expand", "max_depth_stage",
                 "act_mem_M", "mem_access_M", "depth_x_kernel", "min_res", "expand_per_block"]


def arch_features(arch: Dict) -> np.ndarray:
    """Return the 10-element hardware-aware feature vector for a subnet.

    Args:
        arch: architecture dict with keys ``depths``, ``t`` (per-block expansions) and
            ``k`` (per-block kernel sizes).

    Returns:
        ``np.ndarray`` of shape (10,), ordered exactly as ``FEATURE_NAMES``.

    Assumptions:
        Beyond raw MACs, the vector captures activation memory, memory-access traffic, a
        depth×kernel interaction, the minimum spatial resolution reached, and expansion per
        block — the terms that make real latency non-linear in the architecture and that a
        FLOPs-only proxy misses. Spatial resolution starts at 112 and is halved at each
        strided stage, matching the runtime model.
    """
    depths = arch["depths"]
    ks = [k for st in arch["k"] for k in st]
    ts = [t for st in arch["t"] for t in st]
    macs = subnet_macs(arch)
    nb = sum(depths)
    res = 112
    act_mem = 0.0
    mem_access = 0.0
    for si, (in_c, out_c, stride, _md) in enumerate(_STAGES):
        res = res // stride if stride > 1 else res
        for j in range(depths[si]):
            t = arch["t"][si][j] if j < len(arch["t"][si]) else 2
            hidden = out_c * t
            act_mem += hidden * res * res
            mem_access += 2 * hidden * res * res + out_c * in_c
    sum_k = sum(k * k for k in ks)
    depth_x_kernel = nb * (sum_k / max(len(ks), 1))
    expand_per_block = sum(ts) / max(nb, 1)
    return np.array([macs, nb, sum_k, sum(ts), max(depths),
                     act_mem / 1e6, mem_access / 1e6, depth_x_kernel, res, expand_per_block],
                    dtype=float)
