## EDSR + MHCA Baseline (PyTorch)

This workflow fine-tunes and evaluates the **EDSR + MHCA** baseline (WACV 2023, [`lilygeorgescu/MHCA`](https://github.com/lilygeorgescu/MHCA)) using PyTorch while keeping the exact same Med-BSR degradation stream and evaluation protocol used in the main TensorFlow pipeline.

### Prerequisites and File Placement

1. Clone the official [`lilygeorgescu/MHCA`](https://github.com/lilygeorgescu/MHCA) repository.
2. Place the scripts in the following locations inside the cloned repository:
   - Root directory: `degraded_data.py`, and `finetune_mhca.py` (alongside `mhca.py`).
   - `edsr/` subdirectory: `main_edsr.py` (i.e., `edsr/main_edsr.py`, alongside `model.py` and `options.py`).
3. Ensure the pretrained IXI checkpoints (`model_single_input_IXI_x2.pt`, `model_single_input_IXI_x4.pt`) are placed inside `edsr/pretrained_models/`.

---

### 1. Deterministic Data & Fine-Tuning Utilities (`degraded_data.py`)

`degraded_data.py` is the PyTorch equivalent of the Med-BSR degradation pipeline defined in `mammo_degradation.py` (without modifying it). It provides deterministic, seed-controlled HR-to-LR degradation on the fly so that all fine-tuned PyTorch models see the exact same degradation stream, along with shared training utilities (`add_common_args`, `load_pretrained`, `evaluate`, `EarlyStoppingPSNR`, and `run_finetune`).

- **Training:** Each sample is a pure function of `(seed, epoch, image, crop index)`. Random cropping, flips, blur, noise, and operation order are deterministic, and the MST method rotates round-robin (`global_position_in_epoch % 6`).
- **Validation:** Uses a sliding window with `0.1` overlap, fixed `blur -> noise -> downsample` order, `seed = global patch index`, and `method = idx % 6`.
- **Reproducibility Fingerprint:** Saves a JSON log alongside the checkpoint containing SHA-256 hashes of the degradation module and the first training/validation samples.

---

### 2. Fine-Tuning (`finetune_mhca.py`)

Run `finetune_mhca.py` from the root of the cloned MHCA repository to fine-tune the single-channel EDSR+MHCA architecture (`n_resblocks=16`, `n_feats=64`, `res_scale=0.1`, `ratio=0.5`, `use_attention_resblock=True`, `use_mhca_2=True`, `shift_mean=False`).

#### Usage Examples

**Scale $\times 2$:**
```bash
python finetune_mhca.py \
  --scale 2 \
  --train_hr DATA/mammo_train \
  --val_hr DATA/mammo_val
