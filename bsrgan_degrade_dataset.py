#!/usr/bin/env python3
"""BSRGAN-inspired full-image degradation with per-image metadata logging.

Based on the degradation strategy published in cszn/BSRGAN (ICCV 2021), adapted
for whole-image datasets rather than random training patches. It writes LR images
at x2 and/or x4 and a CSV recording every randomized operation and parameter.

Examples
--------
python3 bsrgan_degrade_dataset.py \
  --input-dir /path/to/HR --output-dir /path/to/LR --scale both --seed 2026

python3 bsrgan_degrade_dataset.py \
  --input-dir /path/to/HR --output-dir /path/to/LR --scale 4 --variants-per-image 3

Dependencies: numpy, opencv-python, scipy
Generates mild moderate severe degradation images for testing
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
CV2_INTERPOLATIONS = {
    cv2.INTER_LINEAR: "bilinear",
    cv2.INTER_CUBIC: "bicubic",
    cv2.INTER_AREA: "area",
}

# Severity is controlled jointly by blur, Gaussian noise and JPEG compression.
# Interpolation kernels remain balanced across levels because they are not an
# ordinal measure of degradation strength.
SEVERITY_PROFILES: dict[str, dict[str, tuple[float, float] | tuple[int, int] | float]] = {
    "mild": {
        "isotropic_sigma": (0.1, 0.8),
        "anisotropic_lambda": (0.1, 2.0),
        "noise_sigma_8bit": (2, 8),
        "jpeg_quality": (75, 95),
        "stride_probability": 0.0,
    },
    "moderate": {
        "isotropic_sigma": (0.8, 1.6),
        "anisotropic_lambda": (2.0, 4.0),
        "noise_sigma_8bit": (9, 16),
        "jpeg_quality": (50, 74),
        "stride_probability": 0.25,
    },
    "severe": {
        "isotropic_sigma": (1.6, 2.8),
        "anisotropic_lambda": (4.0, 8.0),
        "noise_sigma_8bit": (17, 25),
        "jpeg_quality": (30, 49),
        "stride_probability": 0.50,
    },
}


@dataclass
class Trace:
    """Exact operations applied to one LR image."""

    image: str
    scale: int
    severity: str
    variant: int
    seed: int | None
    original_size: str
    cropped_size: str
    output_size: str = ""
    pre_downsample: dict[str, Any] = field(default_factory=dict)
    shuffle_order: list[str] = field(default_factory=list)
    blur_operations: list[dict[str, Any]] = field(default_factory=list)
    downsampling_operations: list[dict[str, Any]] = field(default_factory=list)
    noise_operations: list[dict[str, Any]] = field(default_factory=list)
    jpeg_operations: list[dict[str, Any]] = field(default_factory=list)

    def row(self, output_file: str) -> dict[str, str | int | None]:
        return {
            "input_file": self.image,
            "output_file": output_file,
            "scale": self.scale,
            "severity": self.severity,
            "variant": self.variant,
            "seed": self.seed,
            "original_size_hxw": self.original_size,
            "cropped_size_hxw": self.cropped_size,
            "output_size_hxw": self.output_size,
            "pre_downsample": json.dumps(self.pre_downsample, separators=(",", ":")),
            "operation_order": ">".join(self.shuffle_order),
            "blur_kernels": json.dumps(self.blur_operations, separators=(",", ":")),
            "downsampling_kernels": json.dumps(self.downsampling_operations, separators=(",", ":")),
            "noise": json.dumps(self.noise_operations, separators=(",", ":")),
            "jpeg": json.dumps(self.jpeg_operations, separators=(",", ":")),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create BSRGAN-inspired x2/x4 LR images and a metadata CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", required=True, type=Path, help="Folder with HR images; scanned recursively.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Destination root for x2/, x4/ and degradation_log.csv.")
    parser.add_argument("--scale", choices=["2", "4", "both"], default="both", help="Requested degradation scale(s).")
    parser.add_argument(
        "--severity",
        choices=["mild", "moderate", "severe", "all"],
        default="all",
        help="Degradation-strength profile. 'all' creates the three controlled levels.",
    )
    parser.add_argument("--variants-per-image", type=int, default=1, help="Independent randomized LR samples per image and scale.")
    parser.add_argument("--seed", type=int, default=None, help="Base seed for fully reproducible results.")
    parser.add_argument("--output-format", choices=["png", "jpg"], default="png", help="Format used for LR files. PNG avoids an extra encoding loss.")
    parser.add_argument("--jpeg-probability", type=float, default=0.9, help="Probability for the optional in-pipeline JPEG stage.")
    args = parser.parse_args()
    if args.variants_per_image < 1:
        parser.error("--variants-per-image must be at least 1.")
    if not 0.0 <= args.jpeg_probability <= 1.0:
        parser.error("--jpeg-probability must be between 0 and 1.")
    return args


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    axis = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2 + 1e-12))
    return kernel / kernel.sum()


def anisotropic_gaussian_kernel(size: int, theta: float, l1: float, l2: float) -> np.ndarray:
    """Generate the anisotropic Gaussian kernel used by BSRGAN's blur step."""
    coords = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    xx, yy = np.meshgrid(coords, coords)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    covariance = rotation @ np.diag([max(l1, 1e-6), max(l2, 1e-6)]) @ rotation.T
    inv_covariance = np.linalg.inv(covariance)
    positions = np.stack([xx, yy], axis=-1)
    exponent = -0.5 * np.einsum("...i,ij,...j->...", positions, inv_covariance, positions)
    kernel = np.exp(exponent).astype(np.float32)
    return kernel / kernel.sum()


def convolve_image(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return ndimage.convolve(image, kernel, mode="mirror").astype(np.float32)
    return ndimage.convolve(image, kernel[..., None], mode="mirror").astype(np.float32)


def add_blur(
    image: np.ndarray,
    sf: int,
    rng: random.Random,
    severity: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a severity-controlled BSRGAN-style isotropic or anisotropic blur."""
    profile = SEVERITY_PROFILES[severity]
    iso_min, iso_max = profile["isotropic_sigma"]
    anis_min, anis_max = profile["anisotropic_lambda"]
    size = 2 * rng.randint(2, 11) + 3
    if rng.random() < 0.5:
        l1, l2 = rng.uniform(anis_min, anis_max), rng.uniform(anis_min, anis_max)
        theta = rng.random() * np.pi
        kernel = anisotropic_gaussian_kernel(size, theta, l1, l2)
        metadata = {
            "type": "anisotropic_gaussian",
            "size": size,
            "lambda_1": round(l1, 8),
            "lambda_2": round(l2, 8),
            "theta_radians": round(theta, 8),
        }
    else:
        sigma = rng.uniform(iso_min, iso_max)
        kernel = gaussian_kernel(size, sigma)
        metadata = {"type": "isotropic_gaussian", "size": size, "sigma": round(sigma, 8)}
    return np.clip(convolve_image(image, kernel), 0.0, 1.0), metadata


def resize(image: np.ndarray, width: int, height: int, interpolation: int) -> np.ndarray:
    width, height = max(1, int(width)), max(1, int(height))
    return np.clip(cv2.resize(image, (width, height), interpolation=interpolation), 0.0, 1.0).astype(np.float32)


def add_gaussian_noise(
    image: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
    severity: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    noise_min, noise_max = SEVERITY_PROFILES[severity]["noise_sigma_8bit"]
    level = rng.randint(noise_min, noise_max)
    selector = np_rng.random()
    channels = 1 if image.ndim == 2 else image.shape[2]
    if selector > 0.6:
        noise = np_rng.normal(0, level / 255.0, image.shape).astype(np.float32)
        kind = "gaussian_color" if channels > 1 else "gaussian_grayscale"
    elif selector < 0.4:
        shape = image.shape[:2] if image.ndim == 2 else (*image.shape[:2], 1)
        noise = np_rng.normal(0, level / 255.0, shape).astype(np.float32)
        kind = "gaussian_grayscale"
    else:
        # Correlated noise, matching BSRGAN's third Gaussian-noise branch.
        if channels == 1:
            noise = np_rng.normal(0, level / 255.0, image.shape).astype(np.float32)
            kind = "gaussian_grayscale_fallback"
        else:
            matrix = np_rng.random((channels, channels))
            q, _ = np.linalg.qr(matrix)
            covariance = q.T @ np.diag(np_rng.random(channels)) @ q
            covariance *= (25.0 / 255.0) ** 2
            noise = np_rng.multivariate_normal(np.zeros(channels), np.abs(covariance), image.shape[:2]).astype(np.float32)
            kind = "gaussian_correlated_color"
    return np.clip(image + noise, 0.0, 1.0), {"type": kind, "sigma_8bit": level}


def add_jpeg_noise(image: np.ndarray, rng: random.Random, severity: str) -> tuple[np.ndarray, dict[str, Any]]:
    quality_min, quality_max = SEVERITY_PROFILES[severity]["jpeg_quality"]
    quality = rng.randint(quality_min, quality_max)
    encoded_source = np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    success, buffer = cv2.imencode(".jpg", encoded_source, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        raise RuntimeError("OpenCV could not JPEG-encode an image.")
    decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise RuntimeError("OpenCV could not JPEG-decode an image.")
    return decoded.astype(np.float32) / 255.0, {"type": "jpeg_compression", "quality": quality}


def crop_to_scale(image: np.ndarray, sf: int) -> np.ndarray:
    height, width = image.shape[:2]
    cropped_height, cropped_width = height - height % sf, width - width % sf
    if cropped_height < sf or cropped_width < sf:
        raise ValueError(f"Image is too small for x{sf}: {width}x{height}.")
    return image[:cropped_height, :cropped_width].copy()


def degrade_bsrgan_full_image(
    image: np.ndarray,
    sf: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    trace: Trace,
    jpeg_probability: float,
    severity: str,
) -> np.ndarray:
    """BSRGAN pipeline adapted from patch generation to an aligned full image."""
    image = crop_to_scale(image, sf)
    trace.cropped_size = f"{image.shape[0]}x{image.shape[1]}"
    active_sf = sf

    # Original BSRGAN may begin x4 degradation with a half-scale downsample.
    if sf == 4 and rng.random() < 0.25:
        interpolation = rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA])
        image = resize(image, image.shape[1] // 2, image.shape[0] // 2, interpolation)
        active_sf = 2
        trace.pre_downsample = {"applied": True, "kernel": CV2_INTERPOLATIONS[interpolation], "factor": 2}
    else:
        trace.pre_downsample = {"applied": False}

    # BSRGAN uses a random ordering of these seven operations, while forcing the
    # final target-size resize (downsample_3) after downsample_2.
    operation_ids = ["blur_1", "blur_2", "downsample_2", "downsample_3", "gaussian_noise", "jpeg_optional", "camera_sensor_noise"]
    order = rng.sample(operation_ids, len(operation_ids))
    if order.index("downsample_2") > order.index("downsample_3"):
        a, b = order.index("downsample_2"), order.index("downsample_3")
        order[a], order[b] = order[b], order[a]
    trace.shuffle_order = order
    target_height = image.shape[0] // active_sf
    target_width = image.shape[1] // active_sf

    for operation in order:
        if operation.startswith("blur"):
            image, blur_metadata = add_blur(image, active_sf, rng, severity)
            blur_metadata["stage"] = operation
            trace.blur_operations.append(blur_metadata)
        elif operation == "downsample_2":
            if rng.random() >= SEVERITY_PROFILES[severity]["stride_probability"]:
                factor = rng.uniform(1.0, 2.0 * active_sf)
                interpolation = rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA])
                image = resize(image, int(image.shape[1] / factor), int(image.shape[0] / factor), interpolation)
                trace.downsampling_operations.append({
                    "stage": operation,
                    "method": "resize",
                    "kernel": CV2_INTERPOLATIONS[interpolation],
                    "factor": round(factor, 8),
                })
            else:
                sigma = rng.uniform(0.1, 0.6 * active_sf)
                kernel = gaussian_kernel(25, sigma)
                image = convolve_image(image, kernel)
                image = image[::active_sf, ::active_sf, ...]
                image = np.clip(image, 0.0, 1.0)
                trace.downsampling_operations.append({
                    "stage": operation,
                    "method": "gaussian_prefilter_then_stride",
                    "kernel": "gaussian_then_nearest_stride",
                    "gaussian_size": 25,
                    "gaussian_sigma": round(sigma, 8),
                    "factor": active_sf,
                })
        elif operation == "downsample_3":
            interpolation = rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA])
            image = resize(image, target_width, target_height, interpolation)
            trace.downsampling_operations.append({
                "stage": operation,
                "method": "resize_to_target",
                "kernel": CV2_INTERPOLATIONS[interpolation],
                "target_size_hxw": f"{target_height}x{target_width}",
            })
        elif operation == "gaussian_noise":
            image, noise_metadata = add_gaussian_noise(image, rng, np_rng, severity)
            trace.noise_operations.append(noise_metadata)
        elif operation == "jpeg_optional":
            if rng.random() < jpeg_probability:
                image, jpeg_metadata = add_jpeg_noise(image, rng, severity)
                jpeg_metadata["stage"] = operation
                trace.jpeg_operations.append(jpeg_metadata)
            else:
                trace.jpeg_operations.append({"stage": operation, "applied": False})
        elif operation == "camera_sensor_noise":
            # BSRGAN only applies this when an external ISP model is supplied.
            trace.noise_operations.append({"type": "camera_sensor_isp", "applied": False, "reason": "no_isp_model"})

    # This compression is unconditional in the original BSRGAN implementation.
    image, jpeg_metadata = add_jpeg_noise(image, rng, severity)
    jpeg_metadata["stage"] = "jpeg_final"
    trace.jpeg_operations.append(jpeg_metadata)
    trace.output_size = f"{image.shape[0]}x{image.shape[1]}"
    return image


def write_image(path: Path, image: np.ndarray, output_format: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.round(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    params: list[int] = []
    if output_format == "jpg":
        params = [int(cv2.IMWRITE_JPEG_QUALITY), 100]
    if not cv2.imwrite(str(path), array, params):
        raise RuntimeError(f"Could not write: {path}")


def main() -> int:
    args = parse_args()
    if not args.input_dir.is_dir():
        print(f"[ERROR] Input directory does not exist: {args.input_dir}", file=sys.stderr)
        return 2

    input_files = sorted(path for path in args.input_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if not input_files:
        print(f"[ERROR] No supported images found in: {args.input_dir}", file=sys.stderr)
        return 2

    scales = [2, 4] if args.scale == "both" else [int(args.scale)]
    severities = list(SEVERITY_PROFILES) if args.severity == "all" else [args.severity]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | int | None]] = []
    failures = 0
    rng_sequence = np.random.SeedSequence(args.seed) if args.seed is not None else None
    children = rng_sequence.spawn(len(input_files) * len(scales) * len(severities) * args.variants_per_image) if rng_sequence else [None] * (len(input_files) * len(scales) * len(severities) * args.variants_per_image)
    child_index = 0

    for image_path in input_files:
        relative_path = image_path.relative_to(args.input_dir)
        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            print(f"[SKIP] Cannot read: {relative_path}", file=sys.stderr)
            failures += 1
            child_index += len(scales) * len(severities) * args.variants_per_image
            continue
        image = raw.astype(np.float32) / 255.0
        original_size = f"{image.shape[0]}x{image.shape[1]}"
        for severity in severities:
            for scale in scales:
                for variant in range(1, args.variants_per_image + 1):
                    child = children[child_index]
                    child_index += 1
                    generated_seed = int(child.generate_state(1)[0]) if child is not None else None
                    rng = random.Random(generated_seed)
                    np_rng = np.random.default_rng(generated_seed)
                    suffix = f"_v{variant}" if args.variants_per_image > 1 else ""
                    output_rel = relative_path.with_suffix("")
                    dataset_name = args.input_dir.name
                    output_path = args.output_dir / f"Lowx{scale}" / dataset_name / severity / output_rel.parent / f"{output_rel.name}{suffix}.{args.output_format}"                    trace = Trace(str(relative_path), scale, severity, variant, generated_seed, original_size, original_size)
                    try:
                        degraded = degrade_bsrgan_full_image(image.copy(), scale, rng, np_rng, trace, args.jpeg_probability, severity)
                        write_image(output_path, degraded, args.output_format)
                        rows.append(trace.row(str(output_path.relative_to(args.output_dir))))
                        print(f"[OK] {severity} x{scale} {relative_path} -> {output_path.relative_to(args.output_dir)}")
                    except Exception as exc:  # keep processing a batch even if one image fails
                        failures += 1
                        print(f"[SKIP] {severity} x{scale} {relative_path}: {exc}", file=sys.stderr)

    log_path = args.output_dir / "degradation_log.csv"
    fields = [
        "input_file", "output_file", "scale", "severity", "variant", "seed", "original_size_hxw", "cropped_size_hxw", "output_size_hxw",
        "pre_downsample", "operation_order", "blur_kernels", "downsampling_kernels", "noise", "jpeg",
    ]
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCompleted: {len(rows)} degraded image(s).")
    print(f"Metadata CSV: {log_path}")
    if failures:
        print(f"Completed with {failures} skipped item(s).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
