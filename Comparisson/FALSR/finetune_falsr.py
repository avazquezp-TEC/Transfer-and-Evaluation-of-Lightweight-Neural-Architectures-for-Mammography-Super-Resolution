#!/usr/bin/env python3
"""
finetune_falsr.py
=================
Fine-tuning of FALSR-A / B / C (x2, TensorFlow) using the Med-BSR degradation
from mammo_degradation.py.

Reuses the data pipeline from IV_finetune_mammo_SR.py, including the same
cropping, augmentations, deterministic validation, PSNR calculation, and
callbacks.

Location: a directory containing IV_finetune_mammo_SR.py, mammo_degradation.py,
and this file. The FALSR .pb files must be located in
FALSR-master/pretrained_model/.

Capture the tmux pane:
    tmux capture-pane -S - -E - -p > falsrB.txt

Run each variant:
    python finetune_falsr.py --variant A --train_dir DATA/mammo_train --val_dir DATA/mammo_val
    python finetune_falsr.py --variant B --train_dir DATA/mammo_train --val_dir DATA/mammo_val
    python finetune_falsr.py --variant C --train_dir DATA/mammo_train --val_dir DATA/mammo_val

Run all variants and capture their output:
    python finetune_falsr.py --variant A --train_dir DATA/mammo_train --val_dir DATA/mammo_val & tmux capture-pane -S - -E - -p > falsrA.txt & python finetune_falsr.py --variant B --train_dir DATA/mammo_train --val_dir DATA/mammo_val & tmux capture-pane -S - -E - -p > falsrB.txt & python finetune_falsr.py --variant C --train_dir DATA/mammo_train --val_dir DATA/mammo_val & tmux capture-pane -S - -E - -p > falsrC.txt


How to train a frozen graph (.pb)
---------------------------------
The official repository only provides frozen graphs: the weights are stored
as Const nodes. Here, each kernel/bias (the Const nodes feeding a "/read"
node) is converted into a tf.Variable initialized with its original value.
The original graph is then imported using input_map, preserving the original
FALSR operations while making only the weights trainable.

When saving, the updated values are written back into the original GraphDef.
The resulting .pb file retains the same input/output tensors
(input_image_evaluate_y, input_image_evaluate_pbpr, .../target) and remains
compatible with calculate.py.

FALSR operates on luminance Y (from ypbpr) and supports x2 only. For grayscale
mammograms replicated across three channels, Y is the original grayscale image,
while Pb = Pr = 0. The loss is MSE on Y, and the val_psnr metric is computed
using tf.image.psnr with a peak value of 1.0 on the same patches used by the
other TensorFlow models. This is identical to the metric used in
IV_finetune_mammo_SR.py.
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import csv
import datetime
import hashlib
import json
import random
import time

import numpy as np
import tensorflow as tf
from tensorflow.python.framework import tensor_util

import IV_finetune_mammo_SR as base  # Original TensorFlow data pipeline
from mammo_degradation import MammoDegradation

try:
    from tqdm import tqdm
except ImportError:
    # Run without a progress bar.
    def tqdm(x, **kwargs):
        return x


Y_PLACEHOLDER = "input_image_evaluate_y"
PBPR_PLACEHOLDER = "input_image_evaluate_pbpr"
LUMA = np.array(
    [0.299, 0.587, 0.114],
    dtype=np.float32,
)  # rgb2ypbpr (skimage), also used by calculate.py


def rgb_to_y(x: tf.Tensor) -> tf.Tensor:
    """Convert [B, H, W, 3] images in [0, 1] to [B, H, W, 1] luminance.

    For replicated grayscale images, Y is equal to the original grayscale
    channel.
    """
    return tf.reduce_sum(
        x * tf.constant(LUMA),
        axis=-1,
        keepdims=True,
    )


# ==============================================================================
# 1) Frozen graph -> trainable variables
# ==============================================================================

class FrozenFalsr(tf.Module):
    def __init__(self, pb_path: str):
        super().__init__(name="falsr")
        self.pb_path = pb_path

        gd = tf.compat.v1.GraphDef()
        with open(pb_path, "rb") as f:
            # Preserve the original bytes: import_graph_def modifies the
            # GraphDef objects passed to it.
            self._raw = f.read()

        gd.ParseFromString(self._raw)
        self.full_gd = gd
        nodes = {n.name: n for n in gd.node}

        # Weights are Const nodes feeding an Identity node named "<name>/read"
        # (kernels and biases of each layer).
        self.weight_names = []
        for n in gd.node:
            if n.op == "Identity" and n.name.endswith("/read") and len(n.input) == 1:
                src = n.input[0].split(":")[0]
                if nodes[src].op == "Const":
                    self.weight_names.append(src)

        if not self.weight_names:
            raise ValueError(
                f"{pb_path}: no weights found (is this a FALSR graph?)"
            )

        self.vars = [
            tf.Variable(
                tensor_util.MakeNdarray(nodes[n].attr["value"].tensor),
                trainable=True,
                name=f"w{i}",
            )
            for i, n in enumerate(self.weight_names)
        ]

        y_out = [
            n.name
            for n in gd.node
            if n.name.endswith("/yout/BiasAdd")
        ]
        if len(y_out) != 1:
            raise ValueError(
                f"{pb_path}: expected exactly one Y output tensor "
                "(yout/BiasAdd)"
            )

        self.y_out_node = y_out[0]

        # Extract only the Y branch, excluding PbPr and RGB conversion,
        # as well as the original weight values.
        sub = tf.compat.v1.graph_util.extract_sub_graph(
            gd,
            [self.y_out_node],
        )
        drop = set(self.weight_names)

        self.sub_gd = tf.compat.v1.GraphDef()
        self.sub_gd.node.extend(
            [n for n in sub.node if n.name not in drop]
        )

        for n in self.sub_gd.node:
            # Remove device-placement constraints (_class) that refer to
            # the deleted Const nodes.
            if "_class" in n.attr:
                del n.attr["_class"]

        self.sub_gd.versions.CopyFrom(gd.versions)

    @property
    def n_params(self) -> int:
        return int(sum(int(np.prod(v.shape)) for v in self.vars))

    def read_weights(self):
        """Read the weights as tensors from the current graph.

        This method is intended to be called from within tf.function.
        """
        return [tf.identity(v) for v in self.vars]

    def forward_y(self, y, weights=None):
        """Run the Y branch of FALSR.

        Args:
            y: Input tensor with shape [B, H, W, 1] and values in [0, 1].
            weights: Tensors returned by read_weights(), used to compute
                gradients with tf.gradients.

        Returns:
            Super-resolved luminance tensor with shape [B, 2H, 2W, 1].

        This method must be called from within tf.function.
        """
        weights = self.read_weights() if weights is None else weights

        input_map = {f"{Y_PLACEHOLDER}:0": y}
        for name, w in zip(self.weight_names, weights):
            input_map[f"{name}:0"] = w

        out, = tf.graph_util.import_graph_def(
            self.sub_gd,
            input_map=input_map,
            return_elements=[f"{self.y_out_node}:0"],
            name="falsr",
        )
        return out

    @tf.function(
        input_signature=[
            tf.TensorSpec([None, None, None, 1], tf.float32)
        ]
    )
    def predict_y(self, y):
        return self.forward_y(y)

    def export_pb(self, path: str) -> None:
        """Save the current weights into a copy of the original GraphDef.

        The exported graph retains the original tensor names.
        """
        gd = tf.compat.v1.GraphDef()
        gd.ParseFromString(
            self._raw
        )  # Use a clean copy; only the weight values are updated.

        nodes = {n.name: n for n in gd.node}
        for name, var in zip(self.weight_names, self.vars):
            nodes[name].attr["value"].tensor.CopyFrom(
                tf.make_tensor_proto(var.numpy())
            )

        os.makedirs(
            os.path.dirname(os.path.abspath(path)),
            exist_ok=True,
        )
        with open(path, "wb") as f:
            f.write(gd.SerializeToString())

    def get_weights(self):
        return [v.numpy() for v in self.vars]


def verify_conversion(net: FrozenFalsr) -> float:
    """Compare the variable-based Y branch with the original frozen graph."""
    rng = np.random.default_rng(0)
    y = rng.random((1, 37, 53, 1)).astype(np.float32)

    ours = net.predict_y(tf.constant(y)).numpy()

    ref_gd = tf.compat.v1.GraphDef()
    ref_gd.ParseFromString(net._raw)

    with tf.Graph().as_default() as g:
        tf.compat.v1.import_graph_def(ref_gd, name="")
        with tf.compat.v1.Session(graph=g) as sess:
            ref = sess.run(
                f"{net.y_out_node}:0",
                {
                    f"{Y_PLACEHOLDER}:0": y,
                    f"{PBPR_PLACEHOLDER}:0": np.zeros(
                        (1, 74, 106, 2),
                        np.float32,
                    ),
                },
            )

    diff = float(np.max(np.abs(ours - ref)))
    print(
        f"-> Graph verification: max |variables - original| = {diff:.2e} "
        f"({net.n_params:,} weights, {len(net.vars)} tensors)"
    )

    if diff > 1e-4:
        raise RuntimeError(
            "Conversion to trainable variables does not reproduce "
            "the original graph."
        )

    return diff


# ==============================================================================
# 2) Reproducible degradation (optional, enabled by default)
# ==============================================================================

def make_reproducible_degradation_fn(scale: int, seed: int):
    """Create a deterministic degradation function compatible with the pipeline.

    Unlike mammo_degradation.make_degradation_fn, this function does not use
    a shared RNG. Each patch seed is derived from the global seed and the
    contents of the HR patch. Therefore, degradation does not depend on the
    order in which tf.data threads call the function.

    The original implementation shares a single RNG across calls.
    """
    def _fn(hr_np: np.ndarray, method_idx: int) -> np.ndarray:
        digest = hashlib.blake2b(
            np.ascontiguousarray(hr_np, dtype=np.float32).tobytes(),
            digest_size=8,
        ).digest()

        s = int(
            np.random.SeedSequence(
                [
                    int(seed),
                    int.from_bytes(digest, "little"),
                ]
            ).generate_state(1, dtype=np.uint32)[0]
        )

        return MammoDegradation(
            scale=scale,
            seed=s,
        )(
            hr_np,
            method_idx=method_idx if method_idx >= 0 else None,
        )

    return _fn


# ==============================================================================
# 3) Training (replica of the callback behavior in the TensorFlow script)
# ==============================================================================

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    return h.hexdigest()


def _hash_batch(lr, hr) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(lr, np.float32).tobytes())
    h.update(np.asarray(hr, np.float32).tobytes())
    return h.hexdigest()


def finetune(args) -> dict:
    scale = args.upscale

    cfg = base.DataCfg(
        ratio=scale,
        patch_size=args.patch_size,
        overlap=args.overlap,
        batch_size=args.batch_size,
        grayscale=True,
    )

    if not args.legacy_degradation:
        # Used by make_train_dataset_randomcrop.
        base.make_degradation_fn = make_reproducible_degradation_fn

    train_steps, train_patches, train_imgs = base.compute_steps_per_epoch(
        args.train_dir,
        cfg,
    )
    val_steps, val_patches, val_imgs = base.compute_steps_per_epoch(
        args.val_dir,
        cfg,
    )

    print(
        f"[DATA] train imgs={train_imgs} patches={train_patches:,} "
        f"steps/epoch={train_steps:,} | "
        f"val imgs={val_imgs} patches={val_patches:,} steps={val_steps:,}"
    )
    print(
        "[DATA] training degradation: "
        f"{'LEGACY (shared RNG, non-reproducible)' if args.legacy_degradation else 'reproducible (per-patch seed)'}"
    )

    train_ds = base.make_train_dataset_randomcrop(
        args.train_dir,
        cfg,
        seed=args.seed + 11,
    )
    val_ds, val_steps = base.make_val_dataset_deterministic(
        args.val_dir,
        cfg,
    )

    # --- Model ----------------------------------------------------------------
    net = FrozenFalsr(args.pb_path)
    verify_conversion(net)

    if args.cosine_lr:
        lr_arg = tf.keras.optimizers.schedules.CosineDecay(
            args.lr,
            args.max_epochs * train_steps,
            alpha=0.0,
        )
    else:
        lr_arg = args.lr

    opt = tf.keras.optimizers.AdamW(
        learning_rate=lr_arg,
        weight_decay=1e-8,
        epsilon=1e-7,
    )
    opt.build(net.vars)

    @tf.function
    def train_step(lr_rgb, hr_rgb):
        y_lr, y_hr = rgb_to_y(lr_rgb), rgb_to_y(hr_rgb)

        # GradientTape does not register the operations created by
        # import_graph_def, so gradients are computed using tf.gradients.
        w = net.read_weights()
        y_sr = net.forward_y(y_lr, w)
        loss = tf.reduce_mean(tf.square(y_sr - y_hr))
        grads = tf.gradients(loss, w)

        opt.apply_gradients(zip(grads, net.vars))
        return loss

    @tf.function
    def eval_step(lr_rgb, hr_rgb):
        y_lr, y_hr = rgb_to_y(lr_rgb), rgb_to_y(hr_rgb)
        y_hr = tf.clip_by_value(y_hr, 0.0, 1.0)
        y_sr = tf.clip_by_value(net.forward_y(y_lr), 0.0, 1.0)

        bic = tf.clip_by_value(
            tf.image.resize(
                y_lr,
                tf.shape(y_hr)[1:3],
                method="bicubic",
            ),
            0.0,
            1.0,
        )

        return (
            tf.reduce_mean(tf.image.psnr(y_hr, y_sr, max_val=1.0)),
            tf.reduce_mean(tf.image.psnr(y_hr, bic, max_val=1.0)),
        )

    def evaluate():
        ps, bs, n = 0.0, 0.0, 0

        for lr_b, hr_b in tqdm(
            val_ds,
            total=val_steps,
            desc="val",
            leave=False,
        ):
            p, b = eval_step(lr_b, hr_b)
            ps, bs, n = ps + float(p), bs + float(b), n + 1

        return ps / max(1, n), bs / max(1, n)

    # --- Output paths ---------------------------------------------------------
    root = os.path.join(
        f"{args.out_dir}{scale}x",
        "mammo_blindSR",
    )
    stage_dir = os.path.join(root, args.model_name)
    os.makedirs(stage_dir, exist_ok=True)

    best_pb = os.path.join(stage_dir, "mammo_ft_best.pb")
    last_pb = os.path.join(stage_dir, "mammo_ft_last.pb")
    log_csv = os.path.join(stage_dir, "mammo_ft_log.csv")

    # Data pipeline fingerprints (identical fingerprints indicate identical
    # data): first validation batch and first training batch.
    fp_val = _hash_batch(*next(iter(val_ds)))
    fp_train = _hash_batch(
        *next(
            iter(
                base.make_train_dataset_randomcrop(
                    args.train_dir,
                    cfg,
                    seed=args.seed + 11,
                )
            )
        )
    )

    info = {
        "model": args.model_name,
        "pb_source": args.pb_path,
        "pb_sha256": _sha256_file(args.pb_path),
        "scale": scale,
        "seed": args.seed,
        "params": net.n_params,
        "args": vars(args),
        "legacy_degradation": bool(args.legacy_degradation),
        "degradation_module_sha256": _sha256_file(
            os.path.join(
                os.path.dirname(os.path.abspath(base.__file__)),
                "mammo_degradation.py",
            )
        ),
        "fingerprint": {
            "val_first_batch_sha256": fp_val,
            "train_first_batch_sha256": fp_train,
        },
    }

    print(
        "-> Fingerprints:",
        {k: v[:16] for k, v in info["fingerprint"].items()},
    )

    base_psnr, bic_psnr = evaluate()
    print(
        f"-> Validation PSNR BEFORE fine-tuning: {base_psnr:.4f} dB | "
        f"bicubic reference: {bic_psnr:.4f} dB"
    )

    if base_psnr < bic_psnr - 1.0:
        print(
            "[!] The pretrained model performs more than 1 dB below "
            "bicubic interpolation (domain shift or incorrectly loaded weights)."
        )

    # --- Training loop with Keras-like callback behavior ---------------------
    patience_rl = max(2, args.es_patience // 4)

    best_ckpt, es_best, es_wait = -np.inf, -np.inf, 0
    rl_best, rl_wait, lr_now = -np.inf, 0, float(args.lr)

    it = iter(train_ds)
    t0 = time.perf_counter()
    epochs_run = 0

    with open(log_csv, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "loss", "val_psnr", "lr"]
        )

    for epoch in range(1, args.max_epochs + 1):
        losses = []

        bar = tqdm(
            range(train_steps),
            desc=f"epoch {epoch:02d}/{args.max_epochs:02d}",
            leave=False,
        )

        for _ in bar:
            lr_b, hr_b = next(it)
            losses.append(float(train_step(lr_b, hr_b)))

        loss = float(np.mean(losses))
        val_psnr, _ = evaluate()
        epochs_run = epoch

        cur_lr = (
            float(opt.learning_rate)
            if not args.cosine_lr
            else float(lr_arg(opt.iterations))
        )

        print(
            f"Epoch {epoch:02d}/{args.max_epochs:02d} | "
            f"loss(MSE) {loss:.3e} | "
            f"val_psnr {val_psnr:.4f} dB | "
            f"lr {cur_lr:.2e}"
        )

        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow(
                [epoch, loss, val_psnr, cur_lr]
            )

        net.export_pb(last_pb)

        if not np.isfinite(loss):
            print("[!] NaN loss: stopping (TerminateOnNaN).")
            break

        if val_psnr > best_ckpt:  # ModelCheckpoint(save_best_only)
            best_ckpt = val_psnr
            net.export_pb(best_pb)
            print(f"   [*] Best val_psnr -> {best_pb}")

        if not args.cosine_lr:  # ReduceLROnPlateau(factor .5, min 1e-7)
            if val_psnr > rl_best + 1e-4:
                rl_best, rl_wait = val_psnr, 0
            else:
                rl_wait += 1

                if rl_wait >= patience_rl:
                    new_lr = max(lr_now * 0.5, 1e-7)

                    if new_lr < lr_now:
                        print(
                            f"   [lr] ReduceLROnPlateau: "
                            f"{lr_now:.2e} -> {new_lr:.2e}"
                        )

                    lr_now, rl_wait = new_lr, 0
                    opt.learning_rate = lr_now

        if (val_psnr - args.es_min_delta) > es_best:  # EarlyStopping(min_delta)
            es_best, es_wait = val_psnr, 0
        else:
            es_wait += 1
            print(
                f"   [!] No improvement >= {args.es_min_delta} dB: "
                f"patience {es_wait}/{args.es_patience}"
            )

            if es_wait >= args.es_patience:
                print(f"[!] Early stopping at epoch {epoch}.")
                break

    secs = time.perf_counter() - t0

    info.update(
        baseline_psnr=base_psnr,
        bicubic_psnr=bic_psnr,
        best_val_psnr=float(best_ckpt),
        epochs_run=epochs_run,
        seconds=secs,
        best_pb=best_pb,
    )

    with open(os.path.join(stage_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    summary = os.path.join(
        root,
        f"finetune_summary_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv",
    )

    with open(summary, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model_name",
                "source_model",
                "params",
                "best_val_psnr",
                "ft_model_path",
                "Seconds",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "model_name": args.model_name,
                "source_model": args.pb_path,
                "params": net.n_params,
                "best_val_psnr": best_ckpt,
                "ft_model_path": best_pb,
                "Seconds": secs,
            }
        )

    print(
        f"--- Finished. Best val_psnr {best_ckpt:.4f} dB "
        f"(initial {base_psnr:.4f}, bicubic {bic_psnr:.4f}). "
        f"Model: {best_pb} | Summary: {summary} ---"
    )

    return info


def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune FALSR (x2) on mammograms using Med-BSR"
    )

    p.add_argument("--variant", choices=["A", "B", "C"], default="A")
    p.add_argument(
        "--pb_path",
        default=None,
        help="By default, pretrained_model/FALSR-<variant>.pb",
    )
    p.add_argument("--train_dir", default="DATASET/mammo_train")
    p.add_argument("--val_dir", default="DATASET/mammo_val")
    p.add_argument("--out_dir", default="outputs")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--max_epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--patch_size", type=int, default=128)
    p.add_argument(
        "--upscale",
        type=int,
        default=2,
        help="FALSR is only available for x2.",
    )
    p.add_argument("--overlap", type=float, default=0.1)
    p.add_argument("--es_patience", type=int, default=5)
    p.add_argument("--es_min_delta", type=float, default=0.1)
    p.add_argument("--cosine_lr", action="store_true")
    p.add_argument(
        "--legacy_degradation",
        action="store_true",
        help=(
            "Use the original make_degradation_fn "
            "(shared RNG across threads; non-reproducible)."
        ),
    )
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    a = p.parse_args()

    if a.upscale != 2:
        p.error("FALSR is only available for x2.")

    a.model_name = (
        a.model_name
        if hasattr(a, "model_name")
        else f"falsr_{a.variant.lower()}"
    )

    if a.pb_path is None:
        a.pb_path = os.path.join(
            "pretrained_model",
            f"FALSR-{a.variant}.pb",
        )

    if not os.path.isfile(a.pb_path):
        p.error(f"File not found: {a.pb_path}")

    return a


def main():
    args = parse_args()

    base.configure_threads()
    base.configure_runtime(cpu_mode=args.cpu)

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    print(
        f"TensorFlow {tf.__version__} | "
        f"GPUs: {len(tf.config.list_logical_devices('GPU'))} | "
        f"FALSR-{args.variant} x{args.upscale}"
    )

    finetune(args)


if __name__ == "__main__":
    main()