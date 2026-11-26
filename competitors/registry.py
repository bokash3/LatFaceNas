"""
LAT-FaceNAS competitor registry (Stage 13, unified protocol).

One place that builds every competitor network for BOTH the PC benchmark and the phone export,
so the PC and phone numbers always refer to the same architectures.

Competitors
    MobileFaceNet   : our trained baseline (latfacenas/model.py, 512-d head)
    PocketNet       : S-128, S-256, M-128, M-256 (official repo fdbtrs/PocketNet, commit 2f860d7)
    EdgeFace        : XXS, XS (gamma 0.6), S (gamma 0.5) (official repo otroshi/edgeface, commit ce86851)

Latency does not depend on weight values for float32 inference. Official/trained weights are
still loaded when available, so the phone export can be checked numerically against PyTorch.

Accuracies are the published values (PocketNet: Boutros et al., IEEE Access 2022;
EdgeFace: George et al., IEEE T-BIOM 2024). MobileFaceNet accuracy is our trained baseline.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

POCKETNET_GENOTYPE = (
    "Genotype(normal=[[('dw_conv_3x3', 0), ('dw_conv_1x1', 1)], "
    "[('dw_conv_3x3', 2), ('dw_conv_5x5', 0)], [('dw_conv_3x3', 3), ('dw_conv_3x3', 0)], "
    "[('dw_conv_3x3', 4), ('skip_connect', 0)]], normal_concat=range(2, 6), "
    "reduce=[[('dw_conv_3x3', 1), ('dw_conv_7x7', 0)], [('skip_connect', 2), ('dw_conv_5x5', 1)], "
    "[('max_pool_3x3', 0), ('skip_connect', 2)], [('max_pool_3x3', 0), ('max_pool_3x3', 1)]], "
    "reduce_concat=range(2, 6))"
)
POCKETNET_VARIANTS = {
    "PocketNetS-128": dict(C=16, n_layers=18, emb=128),
    "PocketNetS-256": dict(C=16, n_layers=18, emb=256),
    "PocketNetM-128": dict(C=32, n_layers=9, emb=128),
    "PocketNetM-256": dict(C=32, n_layers=9, emb=256),
}
EDGEFACE_VARIANTS = {
    "EdgeFace-XXS": "edgeface_xxs",
    "EdgeFace-XS": "edgeface_xs_gamma_06",
    "EdgeFace-S": "edgeface_s_gamma_05",
}
PUBLISHED = {
    "MobileFaceNet": {"lfw": None, "cfp_fp": None, "agedb_30": None, "source": "our trained baseline"},
    "PocketNetS-128": {"lfw": 99.58, "cfp_fp": 94.21, "agedb_30": 96.10, "source": "Boutros et al. 2022"},
    "PocketNetS-256": {"lfw": 99.66, "cfp_fp": 94.34, "agedb_30": 96.35, "source": "Boutros et al. 2022"},
    "PocketNetM-128": {"lfw": 99.60, "cfp_fp": 95.07, "agedb_30": 96.78, "source": "Boutros et al. 2022"},
    "PocketNetM-256": {"lfw": 99.58, "cfp_fp": 95.66, "agedb_30": 97.17, "source": "Boutros et al. 2022"},
    "EdgeFace-XXS": {"lfw": 99.57, "cfp_fp": 93.63, "agedb_30": 94.92, "source": "George et al. 2024"},
    "EdgeFace-XS": {"lfw": 99.73, "cfp_fp": 94.71, "agedb_30": 96.08, "source": "George et al. 2024"},
    "EdgeFace-S": {"lfw": 99.78, "cfp_fp": 95.74, "agedb_30": 97.03, "source": "George et al. 2024"},
}
ALL_COMPETITORS = ["MobileFaceNet", *POCKETNET_VARIANTS, *EDGEFACE_VARIANTS]


def _with_repo(repo: str | os.PathLike, package: str = "backbones"):
    repo = str(Path(repo).resolve())
    if not os.path.isdir(os.path.join(repo, package)):
        raise SystemExit(f"[!] not a valid repository (no {package}/): {repo}")
    # Both repos use a top-level package called `backbones`; make sure the right one is imported.
    for mod in [m for m in list(sys.modules) if m == package or m.startswith(package + ".")]:
        del sys.modules[mod]
    if repo in sys.path:
        sys.path.remove(repo)
    sys.path.insert(0, repo)
    return repo


def build_mobilefacenet(baseline_ckpt: str | None = None) -> Tuple[nn.Module, str]:
    from latfacenas.model import MobileFaceNet
    model = MobileFaceNet(embedding_size=512)
    note = "random init (latency is weight-independent)"
    if baseline_ckpt and os.path.isfile(baseline_ckpt):
        ck = torch.load(baseline_ckpt, map_location="cpu")
        state = ck
        if isinstance(ck, dict):
            for key in ("net", "model", "state_dict"):
                if key in ck and isinstance(ck[key], dict):
                    state = ck[key]
                    break
        missing, unexpected = model.load_state_dict(state, strict=False)
        note = f"weights from {os.path.basename(baseline_ckpt)} (missing={len(missing)}, unexpected={len(unexpected)})"
    return model.eval(), note


def build_pocketnet(name: str, repo: str) -> Tuple[nn.Module, str]:
    _with_repo(repo)
    import backbones.genotypes as gt
    from backbones.augment_cnn import AugmentCNN
    v = POCKETNET_VARIANTS[name]
    model = AugmentCNN(C=v["C"], n_layers=v["n_layers"], genotype=gt.from_str(POCKETNET_GENOTYPE),
                       stem_multiplier=4, emb=v["emb"])
    return model.eval(), "random init (latency is weight-independent)"


def build_edgeface(name: str, repo: str) -> Tuple[nn.Module, str]:
    repo = _with_repo(repo)
    from backbones import get_model
    key = EDGEFACE_VARIANTS[name]
    model = get_model(key)
    ckpt = os.path.join(repo, "checkpoints", f"{key}.pt")
    note = "random init (latency is weight-independent)"
    if os.path.isfile(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        note = f"official weights {os.path.basename(ckpt)}"
    return model.eval(), note


def build(name: str, pocketnet_repo: str | None = None, edgeface_repo: str | None = None,
          baseline_ckpt: str | None = None) -> Tuple[nn.Module, str]:
    if name == "MobileFaceNet":
        return build_mobilefacenet(baseline_ckpt)
    if name in POCKETNET_VARIANTS:
        if not pocketnet_repo:
            raise SystemExit("[!] --pocketnet-repo is required for PocketNet")
        return build_pocketnet(name, pocketnet_repo)
    if name in EDGEFACE_VARIANTS:
        if not edgeface_repo:
            raise SystemExit("[!] --edgeface-repo is required for EdgeFace")
        return build_edgeface(name, edgeface_repo)
    raise SystemExit(f"[!] unknown competitor: {name}")


@torch.no_grad()
def conv_linear_macs(model: nn.Module) -> float:
    """Conv2d + Linear multiply-accumulates at 1x3x112x112 (M). Attention matmuls are not counted."""
    total = [0]

    def hook(m, inp, out):
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] * m.kernel_size[1]
            total[0] += (m.in_channels // m.groups) * m.out_channels * k * out.shape[2] * out.shape[3]
        elif isinstance(m, nn.Linear):
            n_tokens = out.numel() // out.shape[-1]
            total[0] += m.in_features * m.out_features * n_tokens

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    model(torch.randn(1, 3, 112, 112))
    for h in hs:
        h.remove()
    return total[0] / 1e6


@torch.no_grad()
def condition_batchnorm(model: nn.Module, batches: int = 8, seed: int = 0) -> nn.Module:
    """Give a randomly initialised network sane BatchNorm statistics (random 1x3x112x112 inputs).

    Only buffer values change; the graph, shapes and operator sequence are identical, so latency is
    unaffected. It keeps activations well-scaled so the TFLite-vs-PyTorch conversion check is
    meaningful for competitors whose trained weights are not used.
    """
    g = torch.Generator().manual_seed(seed)
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average
    model.train()
    for _ in range(batches):
        model(torch.randn(4, 3, 112, 112, generator=g))
    model.eval()
    return model


def params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def describe(name: str, model: nn.Module) -> Dict:
    return {"name": name, "params_m": round(params_m(model), 4), "macs_m": round(conv_linear_macs(model), 2),
            "published": PUBLISHED[name]}
