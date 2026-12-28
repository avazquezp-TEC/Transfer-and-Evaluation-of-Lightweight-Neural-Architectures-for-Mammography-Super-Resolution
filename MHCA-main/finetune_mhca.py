#!/usr/bin/env python3
"""
Fine-tuning EDSR + MHCA (WACV 2023, lilygeorgescu/MHCA).

This script only builds the model. Data handling, degradation, metrics,
early stopping, and the training loop are implemented in degraded_data.py
and remain identical across all methods.

Location: Root of the cloned repository (alongside mhca.py and
degraded_data.py / mammo_degradation.py).

Usage:
    python finetune_mhca.py --scale 2 --train_hr DATA/mammo_train --val_hr DATA/mammo_val

The architecture uses `edsr.EDSR` from the repository with the same
configuration flags used for inference in main_edsr.py:
    --n_resblocks 16 --n_feats 64 --res_scale 0.1 --shift_mean=False
    --use_attention_resblock --use_mhca_2 --ratio=0.5

Single input (1 channel).

The checkpoint is saved as a flat state_dict, compatible with the
--pre_train argument in main_edsr.py.
"""

import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

from degraded_data import add_common_args, load_pretrained, run_finetune


ROOT_DIR = Path(__file__).resolve().parent
EDSR_DIR = ROOT_DIR / "edsr"


# Architecture: must match the pretrained weights.
# Do not change when using model_single_input_IXI_x*.pt.
MODEL_CFG = dict(
    n_resblocks=16,
    n_feats=64,
    res_scale=0.1,
    ratio='0.5',
    n_colors=1,
    shift_mean=False,
    rgb_range=255,  # rgb_range is not used when shift_mean=False.
    use_attention_resblock=True,
    use_mhca_2=True,
    use_mhca_3=False,
)


def build_model(scale: int):
    """Build the EDSR model with the MHCA architecture."""
    # edsr.py uses `import common` (absolute import).
    # Therefore, edsr/ must be added to sys.path.
    sys.path.insert(0, str(EDSR_DIR))

    spec = importlib.util.spec_from_file_location(
        "mhca_edsr_module",
        EDSR_DIR / "edsr.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.make_model(
        SimpleNamespace(
            model='EDSR',
            scale=[scale],
            **MODEL_CFG,
        )
    )


def main() -> None:
    """Configure, initialize, and fine-tune the EDSR+MHCA model."""
    parser = argparse.ArgumentParser(
        description="Fine-tuning EDSR+MHCA (x2 / x4)"
    )
    add_common_args(parser)
    args = parser.parse_args()

    model = build_model(args.scale)

    weights = (
        args.weights
        or str(
            EDSR_DIR
            / "pretrained_models"
            / f"model_single_input_IXI_x{args.scale}.pt"
        )
    )

    if not Path(weights).is_file():
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {weights}"
        )

    # With two MHCA branches (use_mhca_3=False), the
    # `spatial_attention_2.*` parameters exist in the model but are not
    # used during the forward pass. Some checkpoints (e.g., x4) were
    # saved without these parameters. This is harmless.
    # Any OTHER missing key still aborts the loading process.
    ignore = (
        ()
        if MODEL_CFG['use_mhca_3']
        else ('spatial_attention_2',)
    )

    load_pretrained(
        model,
        weights,
        allow_partial=args.allow_partial,
        ignore_missing=ignore,
    )

    run_finetune(model, args, method="mhca")


if __name__ == "__main__":
    main()