## EMNAS Baseline (`ours_a` / `ours_b`, PyTorch)

This workflow fine-tunes and evaluates the **EMNAS** models (`ours_a` and `ours_b` at scales $\times 2$ and $\times 4$) from [`douzaikongcheng/EMNAS`](https://github.com/douzaikongcheng/EMNAS) using the shared deterministic Med-BSR degradation stream (`degraded_data.py`) and the unified PyTorch evaluation protocol (`sr_inference.py`).

### Prerequisites and File Placement

1. Clone or download [`douzaikongcheng/EMNAS`](https://github.com/douzaikongcheng/EMNAS).
2. Place the following files in the root of `EMNAS-main/` (alongside `X2/` and `X4/`):
   - `finetune_emnas.py`
   - `infer_emnas.py`
   - `sr_inference.py`
   - Copies of `degraded_data.py` and `mammo_degradation.py` (the SHA-256 fingerprint stored in the output `.json` confirms that the copies match those used in other baselines).
3. Ensure the pretrained checkpoints are located in their default repository paths:
   - `X2/experiment/pt/model/best_x2_ours_a.pt`
   - `X2/experiment/pt/model/best_x2_ours_b.pt`
   - `X4/experiment/pt/model/best_x2_ours_a.pt` *(Note: in `X4/`, the repository filename says `x2`, but the checkpoint weights are for $\times 4$.)*
   - `X4/experiment/pt/model/best_x2_ours_b.pt`

---

### 1. Network Wiring Verification & Fine-Tuning (`finetune_emnas.py`)

`finetune_emnas.py` automatically infers `n_feats`, `tail_fea`, `n_cells`, and the scale ($\times 2$ or $\times 4$) from the checkpoint, and wraps the RGB (`rgb_range=255`) network with `GrayAdapter` so it accepts single-channel mammography inputs in `[0, pixel_range]`. Because `n_resgroups` (cells per residual group in `Network.forward`) is **not** stored inside the checkpoint, it must be verified once per model before fine-tuning.

#### Step 1: Verify `--n_resgroups` on `Set5`

Run `--verify_hr` with 5 HR images from `Set5` to test all valid divisors of `n_cells` and match the Y-channel PSNR reported in the repository logs (`ours_a`: `37.885 dB` at $\times 2$, `31.974 dB` at $\times 4$; `ours_b`: `37.329 dB` at $\times 2$):

```bash
python finetune_emnas.py --variant a --scale 2 --verify_hr DATA/Set5/HR --n_resgroups 4
python finetune_emnas.py --variant b --scale 2 --verify_hr DATA/Set5/HR --n_resgroups 1
python finetune_emnas.py --variant a --scale 4 --verify_hr DATA/Set5/HR --n_resgroups 4
python finetune_emnas.py --variant b --scale 4 --verify_hr DATA/Set5/HR --n_resgroups 1
