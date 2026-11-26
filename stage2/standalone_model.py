"""
Stand-alone (exact-size) network for one LAT-FaceNAS architecture (stage2/PROTOCOL.md section 6).

StandaloneSubnet(arch) has exactly the layers that SuperNet.forward(x, arch) executes, with weights of the
sliced sizes (no unused supernet parameters), and the same initialisation as the stand-alone teacher
(latfacenas.model.MobileFaceNet._init_weights). So:
  - the trained network is the same topology whose latency was measured (FrozenSubnet export);
  - weight decay and parameter counts refer only to the architecture's own weights.

check_equivalence(arch) copies the corresponding supernet slices into a StandaloneSubnet and verifies that
both produce the same embedding (eval and train mode).
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latfacenas.model import ConvBlock, LinearBlock, MobileFaceNet  # noqa: E402
from latfacenas.search_space import SpaceConfig, SuperNet  # noqa: E402

MFN_ARCH = {"depths": [5, 1, 6, 1, 2],
            "t": [[2] * 5, [4], [2] * 6, [4], [2] * 2],
            "k": [[3] * 5, [3], [3] * 6, [3], [3] * 2]}


class StandaloneBottleneck(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int, t: int, k: int):
        super().__init__()
        hidden = in_c * t
        self.use_res = (stride == 1 and in_c == out_c)
        self.expand = ConvBlock(in_c, hidden, k=1)
        self.dw = ConvBlock(hidden, hidden, k=k, s=stride, p=k // 2, groups=hidden)
        self.project = LinearBlock(hidden, out_c, k=1)

    def forward(self, x):
        y = self.project(self.dw(self.expand(x)))
        return x + y if self.use_res else y


class StandaloneSubnet(nn.Module):
    def __init__(self, arch: dict, cfg: SpaceConfig = SpaceConfig()):
        super().__init__()
        self.arch = copy.deepcopy(arch)
        self.stem = ConvBlock(3, 64, k=3, s=2, p=1)
        self.stem_dw = ConvBlock(64, 64, k=3, s=1, p=1, groups=64)
        blocks = []
        for si, (in_c, out_c, stride, max_depth) in enumerate(cfg.stages):
            d = arch["depths"][si]
            if not 1 <= d <= max_depth:
                raise ValueError(f"stage {si}: depth {d} outside 1..{max_depth}")
            for bi in range(d):
                blocks.append(StandaloneBottleneck(in_c if bi == 0 else out_c, out_c,
                                                   stride if bi == 0 else 1,
                                                   arch["t"][si][bi], arch["k"][si][bi]))
        self.blocks = nn.Sequential(*blocks)
        self.conv2 = ConvBlock(128, 512, k=1)
        self.gdconv = LinearBlock(512, 512, k=7, s=1, p=0, groups=512)
        self.conv3 = LinearBlock(512, cfg.embedding_size, k=1)
        self.bn = nn.BatchNorm1d(cfg.embedding_size)
        self._init_weights()

    def _init_weights(self):  # identical to MobileFaceNet._init_weights (the teacher)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.stem_dw(self.stem(x))
        x = self.blocks(x)
        x = self.gdconv(self.conv2(x))
        x = self.conv3(x)
        return self.bn(x.view(x.size(0), -1))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def load_from_supernet(sub: StandaloneSubnet, sup: SuperNet) -> None:
    """Copy the slices that SuperNet.forward(x, sub.arch) uses into sub."""
    def cp_block(dst, src, out_sl=slice(None), in_sl=slice(None), kcrop=None, prelu=True):
        w = src.conv.weight[out_sl][:, in_sl]
        if kcrop is not None:
            w = w[:, :, kcrop, kcrop]
        dst.conv.weight.copy_(w)
        for a in ("weight", "bias", "running_mean", "running_var"):
            getattr(dst.bn, a).copy_(getattr(src.bn, a)[out_sl])
        dst.bn.num_batches_tracked.copy_(src.bn.num_batches_tracked)
        if prelu:
            dst.prelu.weight.copy_(src.prelu.weight[out_sl])

    cp_block(sub.stem, sup.stem)
    cp_block(sub.stem_dw, sup.stem_dw)
    it = iter(sub.blocks)
    for si, blocks in enumerate(sup.stage_blocks):
        for bi in range(sub.arch["depths"][si]):
            dst, src = next(it), blocks[bi]
            t, k = sub.arch["t"][si][bi], sub.arch["k"][si][bi]
            h = src.in_c * t
            off = (src.max_k - k) // 2
            cp_block(dst.expand, src.expand, out_sl=slice(0, h))
            cp_block(dst.dw, src.dw, out_sl=slice(0, h), kcrop=slice(off, off + k))
            cp_block(dst.project, src.project, in_sl=slice(0, h), prelu=False)
    cp_block(sub.conv2, sup.conv2)
    cp_block(sub.gdconv, sup.gdconv, prelu=False)
    cp_block(sub.conv3, sup.conv3, prelu=False)
    sub.bn.load_state_dict(sup.bn.state_dict())


def check_equivalence(arch: dict, seed: int = 0, tol: float = 1e-4) -> dict:
    """Random supernet -> copy slices -> compare embeddings (eval and train mode). CPU, float64."""
    torch.manual_seed(seed)
    sup = SuperNet(SpaceConfig()).double()
    for m in sup.modules():          # non-trivial BN statistics so that eval mode is really tested
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.running_mean.uniform_(-0.1, 0.1); m.running_var.uniform_(0.5, 1.5)
            m.weight.data.uniform_(0.5, 1.5); m.bias.data.uniform_(-0.1, 0.1)
    sub = StandaloneSubnet(arch).double()
    load_from_supernet(sub, sup)
    x = torch.randn(4, 3, 112, 112, dtype=torch.float64)
    out = {}
    for mode in ("eval", "train"):
        sup.train(mode == "train"); sub.train(mode == "train")
        s0 = copy.deepcopy(sup.state_dict()); b0 = copy.deepcopy(sub.state_dict())
        with torch.no_grad():
            d = (sup(x, arch) - sub(x)).abs().max().item()
        sup.load_state_dict(s0); sub.load_state_dict(b0)   # undo running-stat updates
        out[mode] = d
    out["ok"] = all(v < tol for v in (out["eval"], out["train"]))
    return out


def check_mobilefacenet() -> dict:
    """StandaloneSubnet(MFN_ARCH) must have the same parameter count as the teacher class."""
    a, b = n_params(StandaloneSubnet(MFN_ARCH)), n_params(MobileFaceNet(512))
    return {"standalone_mfn_params": a, "teacher_mfn_params": b, "ok": a == b}


if __name__ == "__main__":
    import random
    print("[MobileFaceNet]", check_mobilefacenet())
    rng = random.Random(1)
    sup = SuperNet(SpaceConfig())
    for name, arch in [("mfn", MFN_ARCH), ("max", sup.max_arch()), ("min", sup.min_arch()),
                       ("rand1", sup.sample_arch(rng)), ("rand2", sup.sample_arch(rng))]:
        print(f"[{name}] params {n_params(StandaloneSubnet(arch)) / 1e6:.3f} M | equivalence {check_equivalence(arch)}")
