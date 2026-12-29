"""
Fine-tuning EMNAS (ours_a / ours_b models, x2 and x4) using the common
mammography degradation.

This script only builds the model. Data handling, degradation, metrics, early
stopping, and the training loop are implemented in degraded_data.py (identical
to those used by finetune_mhca.py and finetune_rfdn_beta21.py).

Location: EMNAS-main root directory (alongside X2/ and X4/), with COPIES of
degraded_data.py and mammo_degradation.py. The SHA-256 fingerprint of the
.json file reveals whether the copies differ:

    # 1) ONCE per model: determine the network wiring (see below) using Set5
    #    (5 HR images).
    python finetune_emnas.py --variant a --scale 2 --verify_hr DATA/Set5/HR \
        --n_resgroups 4
    python finetune_emnas.py --variant b --scale 2 --verify_hr DATA/Set5/HR \
        --n_resgroups 1
    python finetune_emnas.py --variant a --scale 4 --verify_hr DATA/Set5/HR \
        --n_resgroups 4
    python finetune_emnas.py --variant b --scale 4 --verify_hr DATA/Set5/HR \
        --n_resgroups 1

    # 2) Fine-tuning.
    python finetune_emnas.py --variant a --scale 2 --n_resgroups 4 \
        --train_hr DATA/mammo_train --val_hr DATA/mammo_val

    python finetune_emnas.py --variant b --scale 2 --n_resgroups 1 \
        --train_hr DATA/mammo_train --val_hr DATA/mammo_val
    python finetune_emnas.py --variant a --scale 4 --n_resgroups 4 \
        --train_hr DATA/mammo_train --val_hr DATA/mammo_val
    python finetune_emnas.py --variant b --scale 4 --n_resgroups 1 \
        --train_hr DATA/mammo_train --val_hr DATA/mammo_val

What can be inferred from the checkpoint itself (and verified completely
when loading):
    n_feats (head), tail_fea (body), number of cells, channels in each cell,
    and the x2/x4 scale (tail).
    ours_a -> genotype / channel
    ours_b -> genotype_ours_b / channel_ours_b (model/genotypes.py)

What is NOT stored in the checkpoint: --n_resgroups (cells per residual group
in Network.forward).

This parameter changes the network function without changing any tensor, so
loading a checkpoint with an incorrect value does not raise an error.
--verify_hr tests all possible values and compares their results against the
Set5 PSNR values reported in the repository logs (a: x2 37.885 / x4 31.974;
b: x2 37.329).

Range: the checkpoints were trained with rgb_range=255 (MeanShift bias =
0.4488*255), using RGB images.
The best model is saved as the Network state_dict (the same format as the
repository's model_best.pt, loadable with --pre_train).
"""

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from degraded_data import add_common_args, load_pretrained, run_finetune


RGB_RANGE = 255.0
GENOTYPES = {
    "a": ("genotype", "channel"),
    "b": ("genotype_ours_b", "channel_ours_b"),
}
CKPT_NAME = {
    "a": "best_x2_ours_a.pt",
    "b": "best_x2_ours_b.pt",
}  # In X4/, the filename says x2, but the checkpoint is for x4.
SET5_REFERENCE = {
    ("a", 2): 37.885,
    ("a", 4): 31.974,
    ("b", 2): 37.329,
}  # Repository logs.


# ------------------------------------------------------------------------------
# Checkpoint loading and architecture inference
# ------------------------------------------------------------------------------
def read_sd(path):
    try:
        ck = torch.load(path, map_location="cpu")
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(ck, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ck and isinstance(ck[key], dict):
                ck = ck[key]
                break

    return {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in ck.items()
    }


def infer_arch(sd, scale):
    cells = [
        int(match.group(1))
        for key in sd
        for match in [re.match(r"cells\.(\d+)\.", key)]
        if match
    ]

    arch = {
        "n_feats": int(sd["head.0.weight"].shape[0]),
        "tail_fea": int(sd["body.0.weight"].shape[0]),
        "n_cells": max(cells) + 1,
    }

    is_x4 = "tail.0.2.weight" in sd
    if is_x4 != (scale == 4):
        raise SystemExit(
            f"The checkpoint is x{4 if is_x4 else 2}, "
            f"but --scale {scale} was requested."
        )

    return arch


# ------------------------------------------------------------------------------
# Import the repository code (parses sys.argv on import: temporarily neutralize it)
# ------------------------------------------------------------------------------
def import_emnas(scale):
    nas_dir = ROOT_DIR / f"X{scale}" / "NAS_SR"
    if not nas_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {nas_dir}")

    sys.path.insert(0, str(nas_dir))
    saved = sys.argv
    sys.argv = [saved[0]]

    try:
        import option_main
        from model import model_sr
    finally:
        sys.argv = saved

    return option_main, model_sr


def build_net(scale, variant, arch, n_resgroups):
    option_main, model_sr = import_emnas(scale)
    a = option_main.args  # The SAME object used globally by model_sr in forward().
    geno, chan = GENOTYPES[variant]

    a.n_resgroups, a.n_resblocks = (
        n_resgroups,
        arch["n_cells"] // n_resgroups,
    )
    a.n_feats, a.tail_fea = arch["n_feats"], arch["tail_fea"]
    a.search_n_feats, a.offset = arch["n_feats"], 0  # Channel factor t = 1.
    a.rgb_range, a.n_colors, a.scale = int(RGB_RANGE), 3, [scale]
    a.genotype, a.geno_channel = geno, chan

    return model_sr.make_model(a)  # Network (internally uses .cuda() for its L1 criterion).


class GrayAdapter(nn.Module):
    """Convert [B,1,h,w] in [0, pixel_range] to RGB Network input [0,255],
    then return [B,1,H,W] in [0, pixel_range].
    """

    def __init__(self, core, pixel_range):
        super().__init__()
        self.core = core
        self.k = RGB_RANGE / float(pixel_range)

    def forward(self, x):
        y = self.core((x * self.k).repeat(1, 3, 1, 1))
        return y.mean(dim=1, keepdim=True) / self.k

    def state_dict(self, *args, **kwargs):  # Save only the original Network keys.
        return self.core.state_dict(*args, **kwargs)


# ------------------------------------------------------------------------------
# Verify network wiring using Set5 (repository protocol: PSNR on Y, border = scale)
# ------------------------------------------------------------------------------
def _psnr_y(sr, hr, scale):
    d = sr.astype(np.float64) - hr.astype(np.float64)
    d = (
        65.738 * d[..., 0]
        + 129.057 * d[..., 1]
        + 25.064 * d[..., 2]
    ) / 256.0
    d = d[scale:-scale, scale:-scale]

    mse = float((d ** 2).mean())
    return 99.0 if mse <= 0 else 20.0 * math.log10(255.0 / math.sqrt(mse))


@torch.no_grad()
def verify_wiring(args, arch, weights):
    paths = sorted(
        p
        for p in Path(args.verify_hr).iterdir()
        if p.suffix.lower() in (
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".tif",
            ".tiff",
        )
    )

    if not paths:
        raise SystemExit(f"No images found in {args.verify_hr}")

    s = args.scale
    pairs, bic = [], []

    for p in paths:
        hr = Image.open(p).convert("RGB")
        w, h = hr.size[0] // s * s, hr.size[1] // s * s
        hr = hr.crop((0, 0, w, h))
        lr = hr.resize((w // s, h // s), Image.BICUBIC)

        pairs.append(
            (
                np.asarray(lr, dtype=np.float32),
                np.asarray(hr, dtype=np.float32),
            )
        )

        up = np.asarray(
            lr.resize((w, h), Image.BICUBIC),
            dtype=np.float32,
        )
        bic.append(_psnr_y(up, pairs[-1][1], s))

    ref = args.expected_psnr or SET5_REFERENCE.get((args.variant, s))

    print(
        f"\n-> {len(paths)} images | "
        f"bicubic reference (Y): {np.mean(bic):.3f} dB | "
        f"expected repository PSNR: {ref if ref else 'unknown'}"
    )

    cands = [
        g
        for g in range(1, arch["n_cells"] + 1)
        if arch["n_cells"] % g == 0
    ]

    device = torch.device("cuda")
    results = {}

    for g in cands:
        net = build_net(s, args.variant, arch, g)
        load_pretrained(net, str(weights), allow_partial=False)
        net.to(device).eval()

        ps = []
        for lr, hr in pairs:
            x = torch.from_numpy(lr).permute(2, 0, 1)[None].to(device)
            sr = (
                net(x)
                .clamp(0, 255)
                .round()[0]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            ps.append(_psnr_y(sr, hr, s))

        results[g] = float(np.mean(ps))
        del net
        torch.cuda.empty_cache()

    print("\n  n_resgroups | PSNR(Y) Set5")
    for g, v in results.items():
        mark = ""
        if ref:
            mark = "  <-- match" if abs(v - ref) <= 0.5 else ""

        print(f"  {g:>11} | {v:8.3f}{mark}")

    if ref:
        best = min(results, key=lambda g: abs(results[g] - ref))
        ok = abs(results[best] - ref) <= 0.5

        print(
            f"\n=> Best candidate: --n_resgroups {best} "
            f"({'matches' if ok else 'does NOT match well'} "
            f"{ref}; tolerance 0.5 dB due to PIL vs. MATLAB bicubic "
            f"rescaling and self-ensemble)."
        )
    else:
        print(
            "\nNo reference available: choose the value with a PSNR clearly "
            "above the bicubic baseline and reasonable for Set5."
        )


def main():
    p = argparse.ArgumentParser(
        description="Fine-tune EMNAS ours_a / ours_b (x2 / x4)"
    )
    add_common_args(p)
    p.add_argument("--variant", choices=list(GENOTYPES), default="a")
    p.add_argument(
        "--n_resgroups",
        type=int,
        default=None,
        help="Cells per residual group. Determine this using --verify_hr.",
    )
    p.add_argument(
        "--verify_hr",
        default=None,
        help="Folder containing Set5 HR images; verification only.",
    )
    p.add_argument("--expected_psnr", type=float, default=None)
    args = p.parse_args()

    weights = (
        Path(args.weights)
        if args.weights
        else ROOT_DIR
        / f"X{args.scale}"
        / "experiment"
        / "pt"
        / "model"
        / CKPT_NAME[args.variant]
    )

    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {weights}")

    arch = infer_arch(read_sd(weights), args.scale)
    print(
        f"-> ours_{args.variant} x{args.scale}: {arch} | "
        f"checkpoint: {weights}"
    )

    if args.verify_hr:
        verify_wiring(args, arch, weights)
        return

    if args.n_resgroups is None or arch["n_cells"] % args.n_resgroups:
        raise SystemExit(
            f"Specify --n_resgroups (a divisor of {arch['n_cells']}). "
            "Determine it first using --verify_hr <Set5 HR folder>."
        )

    core = build_net(
        args.scale,
        args.variant,
        arch,
        args.n_resgroups,
    )
    load_pretrained(
        core,
        str(weights),
        allow_partial=args.allow_partial,
    )  # Must be 100%.

    print(f"-> Parameters: {sum(q.numel() for q in core.parameters()):,}")
    run_finetune(
        GrayAdapter(core, args.pixel_range),
        args,
        method=f"emnas_{args.variant}",
    )


if __name__ == "__main__":
    main()
