"""
Analytic multiply-accumulate (MACs) cost of a subnet.

Single source of truth for the compute cost used everywhere in the project
(search, profiling, predictor features, plots). Kept separate from the search CLI
so any script can import it without pulling in torch or the evolutionary loop.

The count mirrors the MobileFaceNet forward path exactly: stem, five bottleneck
stages, and the ArcFace head. It is analytic (no tensors allocated), so it is
instant and deterministic — suitable for ranking millions of candidates.
"""

from __future__ import annotations
from typing import Dict

from latfacenas.search_space import SpaceConfig


def subnet_macs(arch: Dict, cfg: SpaceConfig = SpaceConfig(), img: int = 112) -> float:
    """Return the MAC count, in millions, of a subnet architecture.

    Args:
        arch: architecture dict with keys ``depths`` (per-stage repeat counts),
            ``t`` (per-block expansion ratios) and ``k`` (per-block kernel sizes).
        cfg: search-space configuration giving the fixed stage channel/stride layout
            and the embedding size. Defaults to the project's standard space.
        img: input resolution in pixels (square). Defaults to 112.

    Returns:
        Multiply-accumulate operations in millions (i.e. raw MACs / 1e6).

    Assumptions:
        Costs the same three convolutions per bottleneck block as the runtime model
        (expand 1x1, depthwise kxk, project 1x1) plus the fixed stem and head; padding
        and bias terms are negligible and omitted, matching the baseline convention.
    """
    macs = 0.0
    # stem: 3->64 conv3x3 stride2 ; stem_dw: 64 dw3x3 stride1
    h = img // 2                                  # after stem stride 2 -> 56
    macs += 3 * 64 * 9 * h * h
    macs += 64 * 9 * h * h                        # stem depthwise
    # stages
    for si, (in_c, out_c, stride, _max_d) in enumerate(cfg.stages):
        depth = arch["depths"][si]
        for bi in range(depth):
            bin_c = in_c if bi == 0 else out_c
            bstride = stride if bi == 0 else 1
            t = arch["t"][si][bi]
            k = arch["k"][si][bi]
            hidden = bin_c * t
            h_out = h // bstride if bi == 0 else h
            # expand 1x1 (at input spatial), dw kxk (at output spatial), project 1x1
            macs += bin_c * hidden * h * h
            macs += hidden * k * k * h_out * h_out
            macs += hidden * out_c * h_out * h_out
            h = h_out
        # update running spatial after the stage's stride (applied in block 0)
    # head: conv2 1x1 128->512, gdconv 7x7 dw, conv3 1x1 512->emb
    macs += 128 * 512 * h * h
    macs += 512 * (h * h) * 1                     # global depthwise
    macs += 512 * cfg.embedding_size
    return macs / 1e6                              # in millions
