#!/usr/bin/env python3
"""Fine-tune RFDN beta21 (322,620 parameters) for x2 mammography SR.

Place this file in the DLSR-PyTorch root directory, alongside:
  - degraded_data.py
  - mammo_degradation.py
  - models/rfdn_6_train_beta21.py
  - models/operations_hh.py

The original RFDN model was pretrained on RGB images with a [0,255] range.
The common medical data pipeline uses [B,1,H,W] tensors and --pixel_range
(default: 65535). The adapter does not modify the RFDN architecture or any
of its weights:

    grayscale -> replicate to RGB -> scale to [0,255] -> RFDN x2
    -> average RGB channels -> rescale to the original range.

Fine-tuning checkpoints are saved as the internal RFDN state_dict, without
the adapter prefix, so this same script can load them again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from degraded_data import add_common_args, load_pretrained, run_finetune
from models.rfdn_6_train_beta21 import RFDN


# Genotype audited from RFDN_beta21_ps128_20210128_1000.pt.
RFDN_BETA21_GENOTYPE = ["conv_1x1", "sep_conv_7x7", "sep_conv_5x5"]
RFDN_RGB_RANGE = 255.0


class RFDNGrayAdapter(nn.Module):
    """degraded_data contract: 1 channel with values in [0, pixel_range]."""

    def __init__(self, core: nn.Module, pixel_range: float) -> None:
        super().__init__()

        if pixel_range <= 0:
            raise ValueError("pixel_range must be greater than zero")

        self.core = core
        self.pixel_range = float(pixel_range)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.size(1) != 1:
            raise ValueError(
                f"RFDNGrayAdapter expects [B,1,H,W]; "
                f"received {tuple(x.shape)}"
            )

        x_rgb = x.repeat(1, 3, 1, 1) * (
            RFDN_RGB_RANGE / self.pixel_range
        )
        sr_rgb = self.core(x_rgb)

        return sr_rgb.mean(dim=1, keepdim=True) * (
            self.pixel_range / RFDN_RGB_RANGE
        )

    def state_dict(self, *args, **kwargs):
        """Save only the original RFDN keys for loading without the adapter."""
        return self.core.state_dict(*args, **kwargs)


def build_core() -> RFDN:
    # This implementation uses a fixed x2 PixelShuffle upsampler.
    return RFDN(
        in_nc=3,
        nf=48,
        num_modules=6,
        out_nc=3,
        upscale=2,
        genotypes=RFDN_BETA21_GENOTYPE,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune the pretrained RFDN beta21 model for mammography "
            "(322,620 parameters, x2)"
        )
    )
    add_common_args(parser)
    args = parser.parse_args()

    if args.scale != 2:
        parser.error(
            "RFDN_beta21_ps128_20210128_1000.pt is only compatible with x2 "
            "(its PixelShuffle factor was audited as 2)."
        )

    default_weights = (
        ROOT_DIR / "checkpoints" / "RFDN_beta21_ps128_20210128_1000.pt"
    )
    weights = Path(args.weights) if args.weights else default_weights

    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {weights}")

    core = build_core()

    # Load weights into the core before wrapping it: all 214/214 tensors
    # must match.
    load_pretrained(
        core,
        str(weights),
        allow_partial=args.allow_partial,
    )

    model = RFDNGrayAdapter(
        core,
        pixel_range=args.pixel_range,
    )

    n_params = sum(p.numel() for p in core.parameters())

    print(
        "-> Architecture: RFDN beta21 | genotype:",
        RFDN_BETA21_GENOTYPE,
    )
    print(f"-> Trainable RFDN parameters: {n_params:,}")
    print(
        "-> Adapter: grayscale [0,pixel_range] -> RGB [0,255] "
        "-> RFDN -> grayscale [0,pixel_range]"
    )

    run_finetune(
        model,
        args,
        method="rfdn_beta21",
    )


if __name__ == "__main__":
    main()
