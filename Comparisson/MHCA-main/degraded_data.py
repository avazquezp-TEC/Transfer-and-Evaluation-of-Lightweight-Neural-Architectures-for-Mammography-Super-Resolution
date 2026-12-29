"""
degraded_data.py
================
HR-to-LR data generation using the Med-BSR degradation in `mammo_degradation.py`
(without modifying it), deterministic for a given seed. Designed so that ALL
fine-tuned PyTorch models see exactly the same degradation stream. Import this
module into each fine-tuning script instead of rewriting the data logic.

Reproducibility guarantees
--------------------------
TRAIN  Each sample is a pure function of (seed, epoch, image, crop index):
         - Random cropping, flips, and degradation (blur, noise, and order) are
           determined by that identifier.
         - MST method = global_position_in_epoch % 6 (round-robin, as in
           IV_finetune_mammo_SR.py).
         - Image order is determined by the sampler using (seed, epoch).
       => Independent of num_workers, model, batch size, and restart count.
VAL    Identical to IV_finetune_mammo_SR.py: sliding window (overlap 0.1),
       seed = global patch index, method = idx % 6, fixed blur->noise->down
       order. Independent of `seed`.

This module also contains all model-independent fine-tuning utilities, so each
finetune_<method>.py script only needs to build its network: add_common_args,
load_pretrained, evaluate, EarlyStoppingPSNR, and run_finetune.

Requires mammo_degradation.py in the same directory (+ scipy, Pillow, numpy,
torch, and tqdm).
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

try:
    import mammo_degradation
    from mammo_degradation import MammoDegradation, N_MST
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "mammo_degradation.py was not found. Place it alongside this file."
    ) from exc

VALID_EXTS = (
    '.png', '.jpg', '.jpeg', '.bmp', '.tiff',
    '.tif', '.webp', '.pgm', '.dcm'
)
VAL_ORDER = [0, 1, 2]  # 0=blur, 1=noise, 2=downsample (fixed during validation)


# ------------------------------------------------------------------------------
# File and image utilities
# ------------------------------------------------------------------------------
def list_images(directory: str | Path) -> list[str]:
    return sorted(
        os.path.join(directory, n)
        for n in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, n))
        and n.lower().endswith(VALID_EXTS)
    )


def load_gray(path: str | Path) -> np.ndarray:
    """Return float32 (H, W) in [0, 1], normalized according to the dtype."""
    ext = Path(path).suffix.lower()
    if ext == '.dcm':
        import pydicom
        ds = pydicom.dcmread(path)
        img = ds.pixel_array.astype(np.float32)
        if hasattr(ds, 'RescaleSlope') and hasattr(ds, 'RescaleIntercept'):
            img = img * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        lo, hi = img.min(), img.max()
        img = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)
    else:
        if ext in ('.tif', '.tiff'):
            import tifffile
            raw = tifffile.imread(path)
        else:
            with Image.open(path) as im:
                raw = np.array(im)
        if raw.dtype == np.uint8:
            img = raw.astype(np.float32) / 255.0
        elif raw.dtype == np.uint16:
            img = raw.astype(np.float32) / 65535.0
        elif np.issubdtype(raw.dtype, np.floating):
            img = raw.astype(np.float32)  # Assumed to already be in [0, 1].
        else:
            img = raw.astype(np.float32)
            img /= 65535.0 if img.max() > 255 else 255.0
    if img.ndim == 3:
        img = img[0] if img.shape[0] == 1 else img[..., :3].mean(axis=-1)
    return np.ascontiguousarray(img, dtype=np.float32)


def get_size(path: str | Path) -> tuple[int, int]:
    """(height, width), reading only the header."""
    ext = Path(path).suffix.lower()
    if ext == '.dcm':
        import pydicom
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        return int(ds.Rows), int(ds.Columns)
    if ext in ('.tif', '.tiff'):
        import tifffile
        with tifffile.TiffFile(path) as tf:
            shp = tf.pages[0].shape
        return int(shp[0]), int(shp[1])
    with Image.open(path) as im:
        w, h = im.size
    return h, w


def count_patches(h: int, w: int, ps: int, overlap: float) -> int:
    """Same formula as in IV_finetune_mammo_SR.py."""
    if h < ps or w < ps:
        return 0
    step = max(1, int(ps * (1.0 - overlap)))
    return ((h - ps) // step + 1) * ((w - ps) // step + 1)


# ------------------------------------------------------------------------------
# Degradation (single entry point: uses MammoDegradation unchanged)
# ------------------------------------------------------------------------------
def degrade_gray(
    hr_gray: np.ndarray, scale: int, seed: int, method_idx: int, order=None
) -> np.ndarray:
    """Grayscale HR (H, W) [0, 1] -> grayscale LR (H/s, W/s) [0, 1].
    The module operates on [H, W, 3]: the channel is replicated, degradation
    is applied, and the three channels are averaged (as in main_edsr.py when
    reading LR images)."""
    hr3 = np.repeat(hr_gray[..., None], 3, axis=-1)
    lr3 = MammoDegradation(scale=scale, seed=int(seed))(
        hr3, method_idx=int(method_idx), order=order
    )
    return lr3.mean(axis=-1).astype(np.float32)


def degradation_module_sha256() -> str:
    """Return the degradation code hash. A change means the stream differs."""
    with open(inspect.getsourcefile(mammo_degradation), 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def _sample_streams(base_seed, epoch, img_idx, j):
    ss = np.random.SeedSequence(
        [int(base_seed), int(epoch), int(img_idx), int(j)]
    )
    crop_ss, deg_ss = ss.spawn(2)
    return (
        np.random.default_rng(crop_ss),
        int(deg_ss.generate_state(1, dtype=np.uint32)[0]),
    )


def _to_tensor(a, pixel_range):
    return torch.from_numpy(np.ascontiguousarray(a))[None] * float(pixel_range)


# ------------------------------------------------------------------------------
# TRAIN
# ------------------------------------------------------------------------------
class EpochSampler(Sampler):
    """Yield epoch/image/crop/global-position keys in deterministic image order.

    Samples from the same image are consecutive, as in Keras flat_map(repeat(k)),
    so each image is decoded only once per group. Image order = f(seed, epoch).
    """

    def __init__(self, n_images, patches_per_image, seed):
        self.n = n_images
        self.k = patches_per_image
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n * self.k

    def __iter__(self):
        perm = np.random.default_rng(
            [int(self.seed), self.epoch, 1]
        ).permutation(self.n)
        gpos = self.epoch * self.n * self.k
        for img in perm:
            for j in range(self.k):
                yield (self.epoch, int(img), j, gpos)
                gpos += 1


class DegradedTrainDataset(Dataset):
    def __init__(self, hr_dir, scale, hr_patch_size=128, pixel_range=65535.0, seed=42):
        self.scale = scale
        self.hp = hr_patch_size
        self.pixel_range = pixel_range
        self.seed = seed
        self.lp = hr_patch_size // scale
        paths, small = [], 0
        for p in list_images(hr_dir):
            h, w = get_size(p)
            if h >= hr_patch_size and w >= hr_patch_size:
                paths.append(p)
            else:
                small += 1
        if small:
            print(
                f"[TRAIN] Warning: discarded {small} images "
                f"smaller than {hr_patch_size}px."
            )
        if not paths:
            raise ValueError(f"[TRAIN] No valid HR images found in {hr_dir}")
        self.paths = paths
        self._cache_path, self._cache_img = None, None
        print(f"[TRAIN] {len(paths)} HR images (degradation is generated on the fly).")

    def __len__(self):
        return len(self.paths)

    def _load(self, i):
        if self._cache_path != i:                          # One-image cache per worker.
            self._cache_img, self._cache_path = load_gray(self.paths[i]), i
        return self._cache_img

    def __getitem__(self, key):
        epoch, img_idx, j, gpos = key
        hr = self._load(img_idx)
        rng, deg_seed = _sample_streams(self.seed, epoch, img_idx, j)
        h, w = hr.shape
        y = int(rng.integers(0, h - self.hp + 1))
        x = int(rng.integers(0, w - self.hp + 1))
        patch = hr[y:y + self.hp, x:x + self.hp]
        if rng.random() < 0.5:
            patch = patch[:, ::-1]
        if rng.random() < 0.5:
            patch = patch[::-1, :]
        patch = np.ascontiguousarray(patch)
        lr = degrade_gray(
            patch, self.scale, deg_seed, method_idx=gpos % N_MST, order=None
        )
        return {
            'LR': _to_tensor(lr, self.pixel_range),
            'HR': _to_tensor(patch, self.pixel_range),
        }


# ------------------------------------------------------------------------------
# VAL
# ------------------------------------------------------------------------------
class DegradedValDataset(Dataset):
    """Each item contains ALL patches from one image (tensors [n, 1, ., .]); use it
    with DataLoader(batch_size=None) and split the patches into batches manually."""

    def __init__(self, hr_dir, scale, hr_patch_size=128, overlap=0.1, pixel_range=65535.0,
                 max_patches=None):
        self.scale = scale
        self.ps = hr_patch_size
        self.overlap = overlap
        self.pixel_range = pixel_range
        self.step = max(1, int(hr_patch_size * (1.0 - overlap)))
        paths, counts = [], []
        for p in list_images(hr_dir):
            h, w = get_size(p)
            n = count_patches(h, w, hr_patch_size, overlap)
            if n > 0:
                paths.append(p)
                counts.append(n)
        if not paths:
            raise ValueError(f"[VAL] No valid HR images found in {hr_dir}")
        self.paths = paths
        self.offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        self.total = int(sum(counts))
        self.selected = None
        if max_patches is not None and max_patches < self.total:
            sel = np.unique(
                np.round(
                    np.linspace(0, self.total - 1, max_patches)
                ).astype(np.int64)
            )
            self.selected = set(sel.tolist())              # Global indices are preserved.
        n_used = self.total if self.selected is None else len(self.selected)
        print(f"[VAL] {len(paths)} images, {self.total} possible patches, {n_used} used.")

    def __len__(self):
        return len(self.paths)

    def patches_of_image(self, i, limit=None):
        img = load_gray(self.paths[i])
        h, w = img.shape
        ps, lp = self.ps, self.ps // self.scale
        lrs, hrs, gidx = [], [], int(self.offsets[i])
        for y in range(0, h - ps + 1, self.step):
            for x in range(0, w - ps + 1, self.step):
                if limit is not None and len(lrs) >= limit:
                    break
                if self.selected is None or gidx in self.selected:
                    hr = np.ascontiguousarray(img[y:y + ps, x:x + ps])
                    # As in IV_finetune_mammo_SR.py: seed = global patch index.
                    lr = degrade_gray(
                        hr, self.scale, gidx,
                        method_idx=gidx % N_MST, order=VAL_ORDER
                    )
                    lrs.append(lr)
                    hrs.append(hr)
                gidx += 1
        if not lrs:
            return {
                'LR': torch.empty(0, 1, lp, lp),
                'HR': torch.empty(0, 1, ps, ps),
            }
        pr = self.pixel_range
        return {'LR': torch.from_numpy(np.stack(lrs))[:, None] * pr,
                'HR': torch.from_numpy(np.stack(hrs))[:, None] * pr}

    def __getitem__(self, i):
        return self.patches_of_image(i)


# ------------------------------------------------------------------------------
# Verification fingerprint: identical fingerprints imply identical degradation streams.
# ------------------------------------------------------------------------------
def _hash_tensors(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().numpy().astype(np.float32).tobytes())
    return h.hexdigest()


def stream_fingerprint(train_ds, sampler, val_ds, n=12):
    """Hash of the first `n` training samples (epoch 1) and validation patches,
    together with the degradation code hash. Runs with identical fingerprints
    use EXACTLY the same data."""
    prev = sampler.epoch
    sampler.set_epoch(1)
    keys = []
    for k in sampler:
        keys.append(k)
        if len(keys) == n:
            break
    sampler.set_epoch(prev)
    tr = [t for k in keys for s in [train_ds[k]] for t in (s['LR'], s['HR'])]
    v = val_ds.patches_of_image(0, limit=n)
    return {
        'degradation_module_sha256': degradation_module_sha256(),
        'train_first_samples_sha256': _hash_tensors(tr),
        'val_first_patches_sha256': _hash_tensors([v['LR'], v['HR']]),
    }


# ==============================================================================
# Fine-tuning utilities shared by ALL PyTorch models
# ==============================================================================
def add_common_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Identical arguments for all methods (the training specification)."""
    p.add_argument("--scale", type=int, default=2, choices=[2, 4])
    p.add_argument("--train_hr", default="DATA/mammo_train")
    p.add_argument("--val_hr", default="DATA/mammo_val")
    p.add_argument(
        "--weights", default=None,
        help="Pretrained checkpoint (default: method-specific checkpoint).",
    )
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min_delta", type=float, default=0.1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_path", default=None)
    p.add_argument("--pixel_range", type=float, default=65535.0,
                   help=(
                       "Intensity range seen by the network (65535 = main_edsr.py). "
                       "Must match training and inference."
                   ))
    p.add_argument("--patches_per_image", type=int, default=12,
                   help=(
                       "Random crops per image and epoch (12, as in "
                       "IV_finetune_mammo_SR.py)."
                   ))
    p.add_argument("--val_max_patches", type=int, default=None,
                   help="Limit validation to N uniformly distributed patches (None = all).")
    p.add_argument("--allow_partial", action="store_true",
                   help=(
                       "Continue even if the checkpoint does not fully match "
                       "the architecture."
                   ))
    p.add_argument("--seed", type=int, default=42,
                   help=(
                       "Seed for the degradation/cropping stream. "
                       "Use the SAME seed for all models."
                   ))
    return p


def load_pretrained(model, path, allow_partial=False, ignore_missing=()):
    """Load weights and VERIFY that they were actually copied (useful when the model
    has a permissive load_state_dict implementation, such as the 'tail' section
    of EDSR.load_state_dict)."""
    try:
        ckpt = torch.load(path, map_location='cpu')
    except Exception:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)

    sd = ckpt
    if isinstance(ckpt, dict):
        for k in ('model_state_dict', 'state_dict', 'model'):
            if k in ckpt and isinstance(ckpt[k], dict):
                sd = ckpt[k]
                break
    sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}

    own = model.state_dict()
    missing = [k for k in own if k not in sd]
    # Missing keys explicitly declared harmless (e.g., parameters unused by the forward pass).
    ignored = [k for k in missing if any(sub in k for sub in ignore_missing)]
    missing = [k for k in missing if k not in ignored]
    if ignored:
        print(f"-> {len(ignored)} checkpoint parameters are intentionally ignored "
              f"({', '.join(ignore_missing)}); their initial values are retained.")
    unexpected = [k for k in sd if k not in own]
    bad_shape = [k for k in sd if k in own and own[k].shape != sd[k].shape]

    if missing or unexpected or bad_shape:
        print(f"[!] Checkpoint discrepancies: {len(missing)} missing, "
              f"{len(unexpected)} unexpected, {len(bad_shape)} with mismatched shapes")
        for name, lst in (("missing", missing), ("unexpected", unexpected), ("shape", bad_shape)):
            for k in lst[:5]:
                print(f"    {name}: {k}")
        if not allow_partial:
            raise RuntimeError("The checkpoint does not match the architecture (use --allow_partial "
                               "only if you understand why).")

    model.load_state_dict(sd, strict=False)

    after = model.state_dict()
    ok = [k for k in sd if k in after and after[k].shape == sd[k].shape
          and torch.equal(after[k].cpu().float(), sd[k].cpu().float())]
    print(f"-> Loaded and verified weights: {len(ok)}/{len(own) - len(ignored)} tensors "
          f"({len(ignored)} ignored) from {path}")


@torch.no_grad()
def evaluate(
    model: nn.Module, loader, device, scale: int,
    pixel_range: float, chunk: int = 32
) -> float:
    """Mean PSNR per patch in [0, 1], with a border crop of `scale` pixels. Each loader
    item is ONE image containing all its patches; patches are processed in chunks
    of `chunk` to avoid exhausting VRAM."""
    model.eval()
    total, n = 0.0, 0
    for item in tqdm(loader, desc="Evaluating", unit="img", leave=False):
        lr_all, hr_all = item['LR'], item['HR']
        for s in range(0, lr_all.size(0), chunk):
            lr = lr_all[s:s + chunk].to(device, non_blocking=True)
            hr = hr_all[s:s + chunk].to(device, non_blocking=True) / pixel_range
            sr = model(lr).clamp(0.0, pixel_range) / pixel_range
            diff = (sr - hr)[..., scale:-scale, scale:-scale]
            mse = (diff ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-10)
            # 100 dB cap; prevents infinity.
            total += (10.0 * torch.log10(1.0 / mse)).sum().item()
            n += mse.numel()
    return total / max(1, n)


class EarlyStoppingPSNR:
    def __init__(self, patience=5, min_delta=0.1, checkpoint_path='best.pth'):
        self.patience, self.min_delta, self.path = patience, min_delta, checkpoint_path
        self.best_psnr, self.counter, self.early_stop = -float('inf'), 0, False

    def __call__(self, val_psnr, model):
        if val_psnr >= self.best_psnr + self.min_delta:
            gain = val_psnr - self.best_psnr if self.best_psnr != -float('inf') else float('nan')
            self.best_psnr, self.counter = val_psnr, 0
            torch.save(model.state_dict(), self.path)      # Flat state_dict.
            print(f"[*] Improvement >= {self.min_delta} dB (Δ={gain:+.4f}). Best: {val_psnr:.4f} dB. "
                  f"Saved to {self.path}")
        else:
            self.counter += 1
            print(f"[!] Insufficient improvement (< {self.min_delta} dB). "
                  f"Patience: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True


def run_finetune(
    model: nn.Module, args, method: str, hr_patch_size: int = 128
) -> dict:
    """Fine-tune `model` (an nn.Module with pretrained weights already loaded).
    Contract: model(x) receives [B, 1, h, w] in the [0, pixel_range] range and
    returns [B, 1, H, W] in the same range. If the network expects a different
    range or number of channels, wrap it in an nn.Module adapter."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"-> Method: {method} | device: {device} | x{args.scale} | "
          f"pixel range: {args.pixel_range:g} | seed: {args.seed}")
    model.to(device)
    save_path = args.save_path or f"best_{method}_x{args.scale}_finetuned.pth"

    # Data (deterministic Med-BSR degradation)
    train_ds = DegradedTrainDataset(
        args.train_hr, args.scale, hr_patch_size, args.pixel_range, args.seed
    )
    val_ds = DegradedValDataset(
        args.val_hr, args.scale, hr_patch_size,
        pixel_range=args.pixel_range, max_patches=args.val_max_patches
    )
    sampler = EpochSampler(len(train_ds), args.patches_per_image, args.seed)
    pin = device.type == 'cuda'
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, drop_last=True,
        num_workers=args.num_workers, pin_memory=pin,
        persistent_workers=args.num_workers > 0
    )
    val_workers = min(args.num_workers, 4)
    val_loader = DataLoader(
        val_ds, batch_size=None, shuffle=False, num_workers=val_workers,
        pin_memory=pin, persistent_workers=val_workers > 0
    )
    if len(train_loader) == 0:
        raise ValueError(
            f"There are fewer samples ({len(sampler)}) than the batch size "
            f"({args.batch_size}). Increase --patches_per_image or decrease "
            "--batch_size."
        )

    # Data stream fingerprint: identical fingerprints mean identical data for every model.
    fp = stream_fingerprint(train_ds, sampler, val_ds)
    print("-> Degradation fingerprint:", {k: v[:16] for k, v in fp.items()})
    info = {'method': method, 'scale': args.scale, 'seed': args.seed, 'args': vars(args),
            'fingerprint': fp}
    json_path = str(Path(save_path).with_suffix('.json'))
    with open(json_path, 'w') as f:
        json.dump(info, f, indent=2)

    # Optimization (L1 + Adam, as in EDSR)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam([q for q in model.parameters() if q.requires_grad],
                                 lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    stopper = EarlyStoppingPSNR(args.patience, args.min_delta, save_path)

    base = evaluate(model, val_loader, device, args.scale, args.pixel_range, args.batch_size)
    print(f"-> Validation PSNR BEFORE fine-tuning: {base:.4f} dB")

    print("\n--- Starting fine-tuning ---")
    epochs_run = 0
    for epoch in range(1, args.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        running = 0.0
        bar = tqdm(
            train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}",
            unit="batch", leave=False
        )
        for batch in bar:
            lr_i, hr_i = batch['LR'].to(device), batch['HR'].to(device)
            optimizer.zero_grad()
            loss = criterion(model(lr_i), hr_i)
            loss.backward()
            optimizer.step()
            running += loss.item()
            bar.set_postfix(loss=f"{loss.item() / args.pixel_range:.5f}")

        train_loss = running / len(train_loader) / args.pixel_range      # L1 normalized to [0, 1].
        val_psnr = evaluate(
            model, val_loader, device, args.scale,
            args.pixel_range, args.batch_size
        )
        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] | Train L1 (normalized): {train_loss:.6f} "
              f"| Validation PSNR: {val_psnr:.4f} dB")
        epochs_run = epoch

        stopper(val_psnr, model)
        if stopper.early_stop:
            print(f"[!] Early stopping at epoch {epoch}.")
            break

    info.update(baseline_psnr=base, best_psnr=stopper.best_psnr, epochs_run=epochs_run)
    with open(json_path, 'w') as f:
        json.dump(info, f, indent=2)
    print(
        f"--- Finished. Best validation PSNR: {stopper.best_psnr:.4f} dB "
        f"(initial: {base:.4f}). Model: {save_path} | "
        f"Configuration: {json_path} ---"
    )
    return info