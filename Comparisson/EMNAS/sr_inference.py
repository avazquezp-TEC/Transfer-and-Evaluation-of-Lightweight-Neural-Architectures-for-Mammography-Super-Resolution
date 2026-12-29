#!/usr/bin/env python3
"""
sr_inference.py
===============

Common inference and evaluation functionality for all PyTorch models
(MHCA, RFDN/DLSR, EMNAS, ...).

Each infer_<method>.py script only builds the model and loads its weights.
Everything else is implemented here so that all models are evaluated using
EXACTLY the same protocol.

Model contract (same as run_finetune):
    model(x) receives [B,1,h,w] in [0, pixel_range] and returns
    [B,1,H,W] in the same range, where H = h*scale.

Input:
    Provide the folder containing the degraded images (--lr_dir) and the
    folder containing their HR counterparts (--hr_dir). Images are paired
    by identical base names (e.g., img01.tif <-> img01.png).

Metric protocol (computed per image, then averaged):
  1. SR quantized to 16 bits (as saved in the TIFF), and HR read according
     to its dtype and converted to [0,1].
  2. ITU-R BT.601 luminance Y with studio-range coefficients, treating
     grayscale images as replicated RGB channels:
         Y = (16 + 65.481 R + 128.553 G + 24.966 B) / 255
           = (16 + 219 g) / 255
  3. Crop a border of `scale` pixels on each side (2 for x2, 4 for x4)
     from both SR and HR images.
  4. PSNR on Y with a peak value of 1.0 (equivalent to 255 for 8-bit images).
  5. SSIM on Y: 11x11 Gaussian window, sigma=1.5, K1=0.01, K2=0.03,
     data_range=1.0.

Note: Since Y compresses the intensity range (219/255), PSNR on Y is
approximately 1.32 dB higher than PSNR on the raw grayscale images.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import tifffile
import torch
from skimage.metrics import structural_similarity
from tqdm import tqdm

from degraded_data import get_size, list_images, load_gray


def add_infer_args(p):
    p.add_argument("--scale", type=int, default=2, choices=[2, 4])
    p.add_argument(
        "--lr_dir",
        required=True,
        help="Folder containing the degraded (LR) images.",
    )
    p.add_argument(
        "--hr_dir",
        default=None,
        help="Folder containing the HR images; base names must match the LR images.",
    )
    p.add_argument(
        "--weights",
        required=True,
        help="Checkpoint (fine-tuned or pretrained).",
    )
    p.add_argument(
        "--out_dir",
        required=True,
        help="Output directory for the SR TIFF files and metrics.",
    )
    p.add_argument(
        "--pixel_range",
        type=float,
        default=65535.0,
        help="Must match the value used during fine-tuning.",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    p.add_argument(
        "--tile",
        type=int,
        default=0,
        help="Tile size in LR pixels (0 = full image). Use this if VRAM is insufficient.",
    )
    p.add_argument(
        "--tile_overlap",
        type=int,
        default=16,
        help="Overlap in LR pixels on each side of a tile.",
    )
    p.add_argument(
        "--no_save",
        action="store_true",
        help="Do not save SR TIFF files (compute metrics only).",
    )
    p.add_argument(
        "--no_metrics",
        action="store_true",
        help="Do not compute metrics, even if --hr_dir is provided.",
    )
    return p


# ------------------------------------------------------------------------------
# LR <-> HR pairing
# ------------------------------------------------------------------------------
def build_pairs(lr_dir, hr_dir, scale):
    lr_files = [Path(p) for p in list_images(lr_dir)]

    if not lr_files:
        raise ValueError(f"No compatible images found in {lr_dir}")

    if not hr_dir:
        return [(p, None) for p in lr_files]

    by_stem = {}
    for p in map(Path, list_images(hr_dir)):
        by_stem.setdefault(p.stem, []).append(p)

    dup = [stem for stem, files in by_stem.items() if len(files) > 1]
    if dup:
        raise ValueError(
            f"Duplicate base names in {hr_dir} (ambiguous pairing): {dup[:5]}"
        )

    pairs, no_hr, bad = [], [], []

    for lp in lr_files:
        hp = by_stem.get(lp.stem, [None])[0]

        if hp is None:
            no_hr.append(lp.name)
            continue

        (lh, lw), (hh, hw) = get_size(str(lp)), get_size(str(hp))

        if (hh, hw) != (lh * scale, lw * scale):
            bad.append(
                f"{lp.stem}: LR {lh}x{lw} -> expected HR "
                f"{lh * scale}x{lw * scale}, found {hh}x{hw}"
            )
        else:
            pairs.append((lp, hp))

    if bad:
        raise ValueError(
            f"{len(bad)} pairs have dimensions incompatible with x{scale}. "
            f"Examples:\n  " + "\n  ".join(bad[:5])
        )

    if not pairs:
        raise ValueError(
            f"No matching base names found between {lr_dir} and {hr_dir}."
        )

    if no_hr:
        print(
            f"[!] {len(no_hr)} LR images have no HR counterpart with the same "
            f"name (they will be processed without metrics): {no_hr[:3]}..."
        )

    return pairs + [(Path(lr_dir) / name, None) for name in no_hr]


# ------------------------------------------------------------------------------
# Metrics on luminance Y, with a border crop of `scale` pixels
# ------------------------------------------------------------------------------
def luma(gray01):
    """Convert grayscale [0,1], treated as replicated RGB, to BT.601 Y in [16/255, 235/255]."""
    return (16.0 + 219.0 * gray01) / 255.0


def metrics_y(sr01, hr01, scale):
    if sr01.shape != hr01.shape:
        raise ValueError(f"SR {sr01.shape} and HR {hr01.shape} have different dimensions.")

    sr_y = luma(sr01.astype(np.float64))[scale:-scale, scale:-scale]
    hr_y = luma(hr01.astype(np.float64))[scale:-scale, scale:-scale]

    if min(sr_y.shape) < 11:
        raise ValueError(
            f"Valid region {sr_y.shape} is smaller than the 11-pixel SSIM window."
        )

    mse = max(float(np.mean((sr_y - hr_y) ** 2)), 1e-10)
    psnr = 10.0 * np.log10(1.0 / mse)

    ssim = structural_similarity(
        hr_y,
        sr_y,
        data_range=1.0,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
        win_size=11,
    )

    return float(psnr), float(ssim)


# ------------------------------------------------------------------------------
# Inference (full image or tiled)
# ------------------------------------------------------------------------------
def _tile_starts(n, t, overlap):
    """Return tile start positions for n pixels; adjust the last tile to the edge without duplicates."""
    if n <= t:
        return [0]

    stride = t - 2 * overlap
    starts = list(range(0, n - t + 1, stride))

    if starts[-1] != n - t:
        starts.append(n - t)

    return starts


@torch.no_grad()
def super_resolve(model, lr, scale, tile, overlap):
    _, _, h, w = lr.shape

    if tile <= 0 or (h <= tile and w <= tile):
        return model(lr)

    if overlap < 0 or 2 * overlap >= tile:
        raise ValueError("tile_overlap must be >= 0 and smaller than tile/2")

    th, tw = min(tile, h), min(tile, w)

    out = torch.zeros(
        (1, 1, h * scale, w * scale),
        device=lr.device,
        dtype=lr.dtype,
    )
    wgt = torch.zeros_like(out)

    for y0 in _tile_starts(h, th, overlap):
        y1 = y0 + th

        for x0 in _tile_starts(w, tw, overlap):
            x1 = x0 + tw
            sr = model(lr[..., y0:y1, x0:x1])

            ct = 0 if y0 == 0 else overlap
            cb = 0 if y1 == h else overlap
            cl = 0 if x0 == 0 else overlap
            cr = 0 if x1 == w else overlap

            dst = (
                ...,
                slice((y0 + ct) * scale, (y1 - cb) * scale),
                slice((x0 + cl) * scale, (x1 - cr) * scale),
            )
            src = (
                ...,
                slice(ct * scale, sr.size(-2) - cb * scale),
                slice(cl * scale, sr.size(-1) - cr * scale),
            )

            out[dst] += sr[src]
            wgt[dst] += 1

    return out / wgt.clamp_min(1)


def run_inference(model, args, method, extra_info=None):
    s = args.scale

    if args.pixel_range <= 0:
        raise ValueError("pixel_range must be > 0")

    for name, directory in (
        ("--lr_dir", args.lr_dir),
        ("--hr_dir", args.hr_dir),
    ):
        if directory and not Path(directory).is_dir():
            raise NotADirectoryError(f"Directory specified by {name} does not exist: {directory}")

    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch cannot detect a GPU.")

    pairs = build_pairs(args.lr_dir, args.hr_dir, s)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    print(
        f"-> {method} x{s} | {n_params:,} parameters | {device} | "
        f"{len(pairs)} images | metrics: Y (BT.601), border {s} px"
    )

    rows = []

    for lr_path, hr_path in tqdm(pairs, desc="Running inference", unit="img"):
        lr_np = load_gray(str(lr_path))
        lr = (
            torch.from_numpy(np.ascontiguousarray(lr_np))[None, None].to(device)
            * args.pixel_range
        )

        try:
            sr = super_resolve(
                model,
                lr,
                s,
                args.tile,
                args.tile_overlap,
            )
        except torch.cuda.OutOfMemoryError as e:
            raise RuntimeError(
                f"Insufficient VRAM for {lr_path.name} ({lr_np.shape}). "
                "Retry with --tile 512 --tile_overlap 16."
            ) from e

        sr_np = (
            sr[0, 0]
            .clamp(0.0, args.pixel_range)
            .float()
            .cpu()
            .numpy()
            / args.pixel_range
        )

        sr_u16 = np.rint(
            sr_np.clip(0.0, 1.0) * 65535.0
        ).astype(np.uint16)

        sr_file = f"{lr_path.stem}_sr_x{s}.tif"

        if not args.no_save:
            tifffile.imwrite(out_dir / sr_file, sr_u16)

        row = {
            "lr_file": lr_path.name,
            "hr_file": hr_path.name if hr_path else "",
            "sr_file": "" if args.no_save else sr_file,
            "lr_h": lr_np.shape[0],
            "lr_w": lr_np.shape[1],
            "sr_h": sr_u16.shape[0],
            "sr_w": sr_u16.shape[1],
            "psnr_y_db": "",
            "ssim_y": "",
        }

        if hr_path is not None and not args.no_metrics:
            psnr, ssim = metrics_y(
                sr_u16.astype(np.float32) / 65535.0,
                load_gray(str(hr_path)),
                s,
            )
            row["psnr_y_db"], row["ssim_y"] = (
                f"{psnr:.6f}",
                f"{ssim:.8f}",
            )

        rows.append(row)

    csv_path = out_dir / "inference_metrics.csv"

    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ps = [
        float(row["psnr_y_db"])
        for row in rows
        if row["psnr_y_db"] != ""
    ]
    ss = [
        float(row["ssim_y"])
        for row in rows
        if row["ssim_y"] != ""
    ]

    summary = {
        "method": method,
        "scale": s,
        "weights": str(args.weights),
        "n_images": len(rows),
        "n_with_metrics": len(ps),
        "psnr_y_mean_db": float(np.mean(ps)) if ps else None,
        "ssim_y_mean": float(np.mean(ss)) if ss else None,
        "protocol": {
            "luma": "BT.601 studio swing (16+219*g)/255",
            "shave_px": s,
            "psnr_peak": 1.0,
            "ssim": "gaussian 11x11 sigma 1.5, data_range 1.0",
        },
        "pixel_range": args.pixel_range,
        "tile": args.tile,
        **(extra_info or {}),
    }

    with (out_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    if ps:
        print(
            f"-> Mean PSNR(Y): {np.mean(ps):.4f} dB | "
            f"Mean SSIM(Y): {np.mean(ss):.6f} "
            f"({len(ps)}/{len(rows)} pairs with HR)"
        )
    else:
        print(
            "-> No metrics computed (no --hr_dir was provided, --no_metrics "
            "was specified, or no matching filenames were found)."
        )

    print(f"-> CSV: {csv_path} | summary: {out_dir / 'summary.json'}")

    return summary
