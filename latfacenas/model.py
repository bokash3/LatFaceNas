"""
model.py
========
A lightweight face-recognition model for real-time work:
  - MobileFaceNet backbone  -> 512-d face embedding (~1M params, 112x112 input)
  - ArcFaceHead             -> additive angular margin classification head

The backbone is your Paper-1 baseline (the same family EdgeFace/PocketNet compare
against). Later, the hardware-aware NAS will search variations of this backbone;
keeping the head fixed (ArcFace) isolates the architecture as the variable.
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Building blocks                                                             #
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    """Conv -> BN -> PReLU."""
    def __init__(self, in_c, out_c, k=1, s=1, p=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.prelu = nn.PReLU(out_c)

    def forward(self, x):
        return self.prelu(self.bn(self.conv(x)))


class LinearBlock(nn.Module):
    """Conv -> BN (no activation), used for linear projections."""
    def __init__(self, in_c, out_c, k=1, s=1, p=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x):
        return self.bn(self.conv(x))


class Bottleneck(nn.Module):
    """Inverted residual (MobileNetV2 style): expand -> depthwise -> project."""
    def __init__(self, in_c, out_c, stride, expansion):
        super().__init__()
        self.use_res = (stride == 1 and in_c == out_c)
        hidden = in_c * expansion
        self.block = nn.Sequential(
            ConvBlock(in_c, hidden, k=1),                                  # expand
            ConvBlock(hidden, hidden, k=3, s=stride, p=1, groups=hidden),  # depthwise
            LinearBlock(hidden, out_c, k=1),                               # project (linear)
        )

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_res else out


# --------------------------------------------------------------------------- #
# MobileFaceNet backbone                                                      #
# --------------------------------------------------------------------------- #
class MobileFaceNet(nn.Module):
    """
    Input : [B, 3, 112, 112] in [-1, 1]
    Output: [B, embedding_size]  (NOT L2-normalized; the ArcFace head normalizes)
    """
    def __init__(self, embedding_size: int = 512):
        super().__init__()
        self.conv1 = ConvBlock(3, 64, k=3, s=2, p=1)                       # 112 -> 56
        self.dw_conv = ConvBlock(64, 64, k=3, s=1, p=1, groups=64)         # 56

        # (in_c, out_c, stride, expansion, repeats)
        cfg = [
            (64, 64, 2, 2, 5),    # 56 -> 28
            (64, 128, 2, 4, 1),   # 28 -> 14
            (128, 128, 1, 2, 6),  # 14
            (128, 128, 2, 4, 1),  # 14 -> 7
            (128, 128, 1, 2, 2),  # 7
        ]
        layers = []
        for in_c, out_c, s, t, n in cfg:
            layers.append(Bottleneck(in_c, out_c, s, t))
            for _ in range(n - 1):
                layers.append(Bottleneck(out_c, out_c, 1, t))
        self.blocks = nn.Sequential(*layers)

        self.conv2 = ConvBlock(128, 512, k=1)                              # 7x7x512
        self.gdconv = LinearBlock(512, 512, k=7, s=1, p=0, groups=512)     # global DW -> 1x1x512
        self.conv3 = LinearBlock(512, embedding_size, k=1)                 # 1x1xemb
        self.bn = nn.BatchNorm1d(embedding_size)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.dw_conv(x)
        x = self.blocks(x)
        x = self.conv2(x)
        x = self.gdconv(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = self.bn(x)
        return x


# --------------------------------------------------------------------------- #
# ArcFace head (additive angular margin)                                      #
# --------------------------------------------------------------------------- #
class ArcFaceHead(nn.Module):
    """
    Implements ArcFace: cos(theta + m) for the target class, scaled by s.
    forward(embeddings, labels) -> logits [B, num_classes] for cross-entropy.
    At inference you don't use this head — you compare backbone embeddings directly.
    """
    def __init__(self, embedding_size: int, num_classes: int, s: float = 64.0, m: float = 0.5):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_size))
        nn.init.xavier_normal_(self.weight)
        # precomputed constants
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)        # threshold for the monotonic region
        self.mm = math.sin(math.pi - m) * m    # safe fallback margin

    def forward(self, embeddings, labels):
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight)).clamp(-1.0, 1.0)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp_min(1e-9))
        phi = cosine * self.cos_m - sine * self.sin_m          # cos(theta + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)  # keep it monotonic
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.s


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


if __name__ == "__main__":
    # quick self-test: shapes + param count (runs on CPU)
    net = MobileFaceNet(embedding_size=512)
    x = torch.randn(2, 3, 112, 112)
    emb = net(x)
    print(f"backbone params : {count_parameters(net)/1e6:.2f} M")
    print(f"embedding shape : {tuple(emb.shape)}  (expect (2, 512))")

    head = ArcFaceHead(512, num_classes=100, s=64.0, m=0.5)
    labels = torch.tensor([3, 7])
    logits = head(emb, labels)
    print(f"logits shape    : {tuple(logits.shape)}  (expect (2, 100))")
    print("[ok] model forward works.")