#!/usr/bin/env python3
"""Inference and evaluation of EMNAS ours_a / ours_b (x2 / x4).

Run this script from the EMNAS-main root directory, alongside
finetune_emnas.py, degraded_data.py, mammo_degradation.py, and
sr_inference.py.

    python infer_emnas.py --variant a --scale 2 --n_resgroups 4 \
        --hr_dir DATA/mammo_test --lr_dir DATA/Lowx2/mammo_test \
        --weights best_emnas_a_x2_finetuned.pth \
        --out_dir DATA/Outx2/emnas_a

    python infer_emnas.py --variant b --scale 2 --n_resgroups 1 \
        --hr_dir DATA/mammo_test --lr_dir DATA/Lowx2/mammo_test \
        --weights best_emnas_b_x2_finetuned.pth \
        --out_dir DATA/Outx2/emnas_b

    python infer_emnas.py --variant a --scale 4 --n_resgroups 4 \
        --hr_dir DATA/mammo_test --lr_dir DATA/Lowx4/mammo_test \
        --weights best_emnas_a_x4_finetuned.pth \
        --out_dir DATA/Outx4/emnas_a

    python infer_emnas.py --variant b --scale 4 --n_resgroups 1 \
        --hr_dir DATA/mammo_test --lr_dir DATA/Lowx4/mammo_test \
        --weights best_emnas_b_x4_finetuned.pth \
        --out_dir DATA/Outx4/emnas_b

Use the same --n_resgroups value as during fine-tuning (see --verify_hr
in finetune_emnas.py).
"""

import argparse

from degraded_data import load_pretrained
from finetune_emnas import (
    GENOTYPES,
    GrayAdapter,
    build_net,
    infer_arch,
    read_sd,
)
from sr_inference import add_infer_args, run_inference


def main():
    parser = argparse.ArgumentParser(description="EMNAS inference")
    add_infer_args(parser)
    parser.add_argument("--variant", choices=list(GENOTYPES), default="a")
    parser.add_argument("--n_resgroups", type=int, required=True)
    parser.add_argument("--allow_partial", action="store_true")
    args = parser.parse_args()

    arch = infer_arch(read_sd(args.weights), args.scale)

    if arch["n_cells"] % args.n_resgroups:
        parser.error(f"--n_resgroups must divide {arch['n_cells']}")

    core = build_net(
        args.scale,
        args.variant,
        arch,
        args.n_resgroups,
    )
    load_pretrained(
        core,
        args.weights,
        allow_partial=args.allow_partial,
    )

    run_inference(
        GrayAdapter(core, args.pixel_range),
        args,
        method=f"emnas_{args.variant}",
        extra_info={
            "variant": args.variant,
            "n_resgroups": args.n_resgroups,
        },
    )


if __name__ == "__main__":
    main()
