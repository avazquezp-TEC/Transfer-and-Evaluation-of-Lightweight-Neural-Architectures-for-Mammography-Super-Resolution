"""
Comparative evaluation script: Author's EDSR model (PyTorch / run.py)
vs. our model.

This script reuses the MST folder structure (one subfolder per downsampling
method) and the PSNR/SSIM pipeline from model_test.py, but replaces Keras
inference with the author's EDSR model defined in `model.py` + `options.py`
(run.py ecosystem).

Key differences from main.py:
  - No degradation step: LR images must already exist in LR_PATH/<method>/.
  - Inference: PyTorch EDSR (single-input mode), not a .keras model.
  - Image tensor format: numpy float32 [0,1] -> torch (1,1,H,W) grayscale
    -> back to numpy.
  - Output saved under Data/Outx{N}/{SET}_edsr/ to avoid mixing with
    our results.
  - PSNR / SSIM are still computed on the Y channel of YCbCr (same
    protocol as model_test.py).

Usage (mirror the CLI arguments expected by run.py):
    python main_edsr.py --model EDSR --scale 4 \
        --n_resblocks 16 --n_feats 64 --res_scale 0.1 \
        --shift_mean=False --use_attention_resblock --use_mhca_2 \
        --ratio=0.5 \
        --pre_train pretrained_models/model_single_input_IXI_x4.pt

All other configuration (paths, SET, MST methods) is defined in the
constants below.
"""

import csv
import os

import numpy as np
import pydicom
import tensorflow as tf  # Only used for PSNR / SSIM computation.
import tifffile
import torch
from PIL import Image

# Author's modules (same directory as run.py).
import model as model_def
from options import args as args_env


# -----------------------------------------------------------------------------
# Image I/O (identical to model_test.py -> load_image_universal)
# -----------------------------------------------------------------------------
def load_image_universal(path: str) -> np.ndarray:
    """
    Load an image in any supported format and return a float32 array
    in [0, 1] with shape (H, W, 3).

    Supported formats: DICOM, TIFF/TIF (8- and 16-bit), PGM, PNG, JPEG,
    and BMP.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".dcm":
        ds = pydicom.dcmread(path)
        img = ds.pixel_array.astype(np.float32)

        if 'RescaleIntercept' in ds and 'RescaleSlope' in ds:
            img = img * ds.RescaleSlope + ds.RescaleIntercept

        img_min, img_max = img.min(), img.max()
        img = (
            (img - img_min) / (img_max - img_min)
            if img_max > img_min
            else np.zeros_like(img)
        )

    elif ext in [".tif", ".tiff"]:
        img = tifffile.imread(path).astype(np.float32)
        img /= 65535.0 if img.max() > 255 else 255.0

    elif ext == ".pgm":
        with Image.open(path) as pil_img:
            img = np.array(pil_img).astype(np.float32)

        img /= 65535.0 if img.max() > 255 else 255.0

    else:
        img_bytes = tf.io.read_file(path)
        img = tf.image.decode_image(
            img_bytes,
            channels=3,
            expand_animations=False,
        )
        img = tf.image.convert_image_dtype(img, tf.float32).numpy()

    if img.ndim == 2:  # Convert grayscale to (H, W, 3).
        img = np.stack([img] * 3, axis=-1)

    return img


# -----------------------------------------------------------------------------
# Y-channel conversion (BT.601, identical to model_test.py)
# -----------------------------------------------------------------------------
def rgb_to_y(img_np: np.ndarray) -> np.ndarray:
    """Convert an RGB image to its Y channel using the BT.601 standard."""
    r, g, b = img_np[..., 0], img_np[..., 1], img_np[..., 2]

    return (
        16.0 / 255.0
        + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0
    ).astype(np.float32)


# -----------------------------------------------------------------------------
# PyTorch tensor preparation (mirrors run.py -> prepare())
# -----------------------------------------------------------------------------
def prepare_tensor(
    numpy_array: np.ndarray,
    device: torch.device,
    precision: str = "single",
) -> torch.Tensor:
    """Convert a NumPy array into a PyTorch tensor on the specified device."""
    tensor = torch.Tensor(numpy_array).to(device)
    return tensor.half() if precision == "half" else tensor


# -----------------------------------------------------------------------------
# Lazy model loader: instantiates EDSR once and reuses it.
# -----------------------------------------------------------------------------
_edsr_model = None


def get_edsr_model() -> model_def.Model:
    """Load the EDSR model once and reuse the initialized instance."""
    global _edsr_model

    if _edsr_model is None:
        print("Loading EDSR model (PyTorch)...")
        _edsr_model = model_def.Model(args_env)
        _edsr_model.eval()

    return _edsr_model


# -----------------------------------------------------------------------------
# Single-image inference with the author's EDSR model.
# -----------------------------------------------------------------------------
def infer_edsr(img_lr: np.ndarray) -> np.ndarray:
    """
    Run the author's EDSR model on a single LR image.

    Input:
        float32 NumPy array (H, W, 3) in [0, 1].

    Output:
        float32 NumPy array (H_sr, W_sr, 3) in [0, 1].

    Conversion steps:
        1. Convert to grayscale (mean of 3 channels) -> (H, W).
        2. Scale to [0, 65535] (uint16 range). The author's model was
           trained on raw uint16 TIFF pixel values, NOT normalized floats.
        3. Reshape to (1, 1, H, W), following the PyTorch convention
           (batch, C, H, W).
        4. Run model.forward(lr, 0).
        5. Extract the (H_sr, W_sr) output, clip to [0, 65535], and
           normalize back to [0, 1].
        6. Replicate the output to (H_sr, W_sr, 3) so the remaining
           pipeline (PSNR/SSIM and image saving) remains format-agnostic.
    """
    device = torch.device("cpu" if args_env.cpu else "cuda")
    model = get_edsr_model()

    # Steps 1-2: Convert to grayscale and scale to the uint16 range.
    gray = img_lr.mean(axis=-1)  # (H, W), float32 [0, 1].
    gray_u16 = (gray * 65535.0).astype(np.float32)  # [0, 65535].

    # Step 3: Reshape to (1, 1, H, W).
    lr_tensor = prepare_tensor(
        gray_u16[np.newaxis, np.newaxis, :, :],  # Add batch and channel dims.
        device,
        precision=args_env.precision,
    )

    # Step 4: Forward pass.
    with torch.no_grad():
        sr_tensor = model(lr_tensor, 0)  # -> (1, 1, H_sr, W_sr).

    # Step 5: Convert back to NumPy and normalize.
    sr_np = sr_tensor[0, 0].cpu().numpy()  # (H_sr, W_sr).
    sr_np = np.clip(sr_np, 0.0, 65535.0) / 65535.0  # [0, 1].

    # Step 6: Replicate the output across three channels.
    return np.stack([sr_np] * 3, axis=-1)  # (H_sr, W_sr, 3).


# -----------------------------------------------------------------------------
# Save SR image (mirrors model_test.py).
# -----------------------------------------------------------------------------
def save_sr_image(output: np.ndarray, path: str) -> None:
    """Save a super-resolved image using the appropriate output bit depth."""
    ext = os.path.splitext(path)[1].lower()

    if ext in [".tif", ".tiff", ".dcm"]:
        tifffile.imwrite(
            path,
            (output * 65535.0).clip(0, 65535).astype(np.uint16),
        )
    else:
        Image.fromarray(
            (output * 255.0).clip(0, 255).astype(np.uint8)
        ).save(path)


# -----------------------------------------------------------------------------
# Main evaluation loop (replaces run_super_resolution_and_psnr from
# model_test.py).
# -----------------------------------------------------------------------------
def run_edsr_and_psnr(
    low_res_path: str,
    ground_truth_path: str,
    output_image_path: str,
    factor_escala: int = 4,
    csv_path: str = "registro_psnr_ssim_edsr.csv",
) -> None:
    """
    Run EDSR inference on LR images, save the SR outputs, and compute
    PSNR / SSIM against the corresponding HR ground-truth images.

    The metric protocol is identical to model_test.py:
        - Y channel of YCbCr (BT.601).
        - Border crop of `factor_escala` pixels on each side.
        - Results saved or updated in a CSV file.
    """
    os.makedirs(output_image_path, exist_ok=True)

    psnr_list, ssim_list = [], []
    resultados = {}

    for archivo in sorted(os.listdir(low_res_path)):
        ruta_lr = os.path.join(low_res_path, archivo)
        ruta_gt = os.path.join(ground_truth_path, archivo)

        if not os.path.isfile(ruta_gt):
            print(f"  [SKIP] No ground truth for: {archivo}")
            continue

        try:
            print(f"  Processing {archivo}...")

            # Load LR image and run EDSR.
            img_lr = load_image_universal(ruta_lr)
            output = infer_edsr(img_lr)  # float32 (H_sr, W_sr, 3) [0, 1].

            # Save the SR image.
            save_sr_image(output, os.path.join(output_image_path, archivo))

            # Load HR ground-truth image.
            high_res = load_image_universal(ruta_gt)

            if high_res.shape != output.shape:
                print(
                    f"  [WARNING] Size mismatch in {archivo} "
                    f"(GT {high_res.shape} vs SR {output.shape}), "
                    "skipping metrics."
                )
                continue

            # Crop image borders.
            m = factor_escala
            high_res_crop = high_res[m:-m, m:-m, :]
            output_crop = output[m:-m, m:-m, :]

            # Compute Y-channel PSNR and SSIM.
            y_true_y = rgb_to_y(high_res_crop)
            y_pred_y = rgb_to_y(output_crop)

            y_true_t = tf.expand_dims(tf.expand_dims(y_true_y, 0), -1)
            y_pred_t = tf.expand_dims(tf.expand_dims(y_pred_y, 0), -1)

            psnr_val = tf.image.psnr(
                y_true_t,
                y_pred_t,
                max_val=1.0,
            ).numpy()[0]

            ssim_val = tf.image.ssim(
                y_true_t,
                y_pred_t,
                max_val=1.0,
            ).numpy()[0]

            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)
            resultados[archivo] = (psnr_val, ssim_val)

            print(
                f"    PSNR: {psnr_val:.4f} dB  |  "
                f"SSIM: {ssim_val:.4f}"
            )

        except Exception as exc:
            print(f"  [ERROR] {archivo}: {exc}")
            continue

    # Print evaluation summary.
    if psnr_list:
        print(f"\n  Mean PSNR : {np.mean(psnr_list):.4f} dB")
        print(f"  Mean SSIM : {np.mean(ssim_list):.4f}")

    # Save or update the CSV file (same logic as model_test.py).
    csv_file = os.path.join(output_image_path, csv_path)

    if os.path.isfile(csv_file):
        with open(csv_file, 'r', newline='', encoding='utf-8') as f:
            rows = list(csv.reader(f))

        for fila in rows:
            if not fila:
                continue

            if fila[0] in resultados:
                psnr_v, ssim_v = resultados[fila[0]]

                while len(fila) < 3:
                    fila.append("")

                fila[1] = f"{psnr_v:.4f}"
                fila[2] = f"{ssim_v:.4f}"

        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            csv.writer(f).writerows(rows)

    else:
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['File', 'PSNR (dB)', 'SSIM'])

            for archivo, (psnr_v, ssim_v) in resultados.items():
                writer.writerow([archivo, f"{psnr_v:.4f}", f"{ssim_v:.4f}"])

    print(f"  Results saved in: {csv_file}")


# -----------------------------------------------------------------------------
# Entry point.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # Configuration.
    SET = "mammo_test"
    SCALE_FACTOR = args_env.scale[0]  # Must match --scale passed to options.py / args_env.

    HR_PATH = f"DATA/{SET}"
    LR_PATH = f"DATA/Lowx{SCALE_FACTOR}/{SET}"  # Pre-existing LR images (no degradation).

    # Save results separately to avoid mixing them with Keras model outputs.
    OUT_BASE = f"DATA/Outx{SCALE_FACTOR}/{SET}_edsrmhca"  # EDSR + MHCA results.

    # Evaluate the dataset.
    lr_method_path = os.path.join(LR_PATH)
    out_method_path = os.path.join(OUT_BASE)

    if not os.path.isdir(lr_method_path):
        print(f"\n[SKIP] Folder not found: {lr_method_path}")
        exit(0)

    print(f"\n{'=' * 60}")
    print(f"LR path    : {lr_method_path}")
    print(f"Output     : {out_method_path}")
    print(f"{'=' * 60}")

    run_edsr_and_psnr(
        low_res_path=lr_method_path,
        ground_truth_path=HR_PATH,
        output_image_path=out_method_path,
        factor_escala=SCALE_FACTOR,
        csv_path="registro_psnr_ssim_edsr.csv",
    )


# Example execution commands:
# python main_edsr2.py --scale 2 --model EDSR --n_resblocks 16 --n_feats 64 \
#     --res_scale 0.1 --shift_mean=False --use_attention_resblock \
#     --use_mhca_2 --ratio=0.5 \
#     --pre_train edsr/pretrained_models/best_mhca_x2_finetuned.pth --cpu

# python edsr/main_edsr2.py --scale 4 --model EDSR --n_resblocks 16 \
#     --n_feats 64 --res_scale 0.1 --shift_mean False \
#     --use_attention_resblock --use_mhca_2 --ratio 0.5 \
#     --pre_train edsr/pretrained_models/best_mhca_x4_finetuned.pth --cpu