## FALSR Baseline (TensorFlow, $\times 2$)

This workflow fine-tunes and evaluates the **FALSR-A / B / C** baselines ($\times 2$ only) from [`xiaomi-automl/FALSR`](https://github.com/xiaomi-automl/FALSR) using the Med-BSR degradation pipeline in `mammo_degradation.py`. Because the official repository only distributes frozen graphs (`.pb`), `finetune_falsr.py` converts the graph's `Const` weights feeding `/read` nodes into trainable `tf.Variable` instances, runs fine-tuning on the luminance channel (Y of YPbPr), and exports updated `.pb` graphs that remain directly compatible with `calculate.py`.

### Prerequisites and File Placement

1. Clone or download [`xiaomi-automl/FALSR`](https://github.com/xiaomi-automl/FALSR).
2. Ensure the pretrained frozen graphs (`FALSR-A.pb`, `FALSR-B.pb`, `FALSR-C.pb`) are located inside `pretrained_model/` (or pass a custom path via `--pb_path`).
3. Place `finetune_falsr.py` alongside `IV_finetune_mammo_SR.py` and `mammo_degradation.py` in the working directory.

---

### 1. Fine-Tuning (`finetune_falsr.py`)

`finetune_falsr.py` reuses the data pipeline, cropping, augmentations, deterministic validation, and PSNR evaluation from `IV_finetune_mammo_SR.py`. It trains with MSE loss on the Y channel, AdamW (`weight_decay=1e-8`, `epsilon=1e-7`), `ModelCheckpoint`, `ReduceLROnPlateau` (unless `--cosine_lr` is set), and `EarlyStopping`.

By default, it uses a **reproducible per-patch degradation seed** derived from the global seed and the HR patch bytes so that degradation does not depend on `tf.data` thread scheduling.

#### Usage Examples

**Run a single variant (A, B, or C):**
```bash
python finetune_falsr.py --variant A --train_dir DATA/mammo_train --val_dir DATA/mammo_val
python finetune_falsr.py --variant B --train_dir DATA/mammo_train --val_dir DATA/mammo_val
python finetune_falsr.py --variant C --train_dir DATA/mammo_train --val_dir DATA/mammo_val
