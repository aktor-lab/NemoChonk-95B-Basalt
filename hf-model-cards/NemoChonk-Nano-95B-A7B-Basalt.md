---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
pipeline_tag: text-generation
tags:
- mistral
- nemochonk
- basalt
- mxfp4
- mxfp8
- exl3
- mtp
- moe
- blackwell
---

# NemoChonk-Nano-95B-A7B-Basalt

**[Recipes, build guide & receipts: aktor-lab/NemoChonk-95B-Basalt](https://github.com/aktor-lab/NemoChonk-95B-Basalt)** | **[Engine: aktor-lab/basalt (`nemochonk-nano-95b`)](https://github.com/aktor-lab/basalt/tree/nemochonk-nano-95b)** | **[All models: huggingface.co/aktor-lab](https://huggingface.co/aktor-lab)**

By **Lasse ([@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz ([@niklaslenz_ai](https://x.com/niklaslenz_ai))**, equal co-authors. Recipes and model card are MIT; model weights and derivative overlays are governed by the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`).

Single-file **Basalt** `.basalt` pack (`NemoChonk-Nano-95B-A7B-Preview.basalt`, `61.92 GB`) plus optional **Hessian-calibrated EXL3 `.ncto` trunk/head overlays** (`1.70-2.30 GB`) for NVIDIA Blackwell GPUs (`sm_120` and `sm_121`).

- **Base `.basalt` pack + in-engine Pixtral CUDA vision (engine commit `3cd95383e`):** bit-exact repacked from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) with zero re-quantization loss (`262,144`-way full-vocab `KL = 1.525e-07` on unified `30cfd50d8`, `1.567e-07` on `35e0a5594`). All **276 Pixtral vision encoder and projector tensors (`3.11 GiB` / `3.34 GB` BF16)** are bundled inside the existing `61.92 GB` pack (`vision/pixtral` + `vision/pixtral.index`) and run directly in-engine via `--vision dynamic` with **zero re-download**, **`0 MiB` idle VRAM overhead** after `images_done()`, **`cos=1.0000000`** PyTorch FP32 reference parity (`rel_l2=3.53e-6` to `2.24e-5`), and dynamic expert lending for 32 GB+ GPUs (`31,138 MiB` peak in simulated 32 GB test). Omitting `--vision` (`--vision off`) remains the default text-only mode.
- **Calibrated EXL3 `.ncto` overlays (`--trunk-overlay`, engine commit `35e0a5594`):** quantize all 200 active dense trunk + 7 MTP projections to 4.0 bpw EXL3 (`mul1` codebook, real FP32 Hessians `H = X^T X` over 524,288 disjoint tokens) while keeping sensitive small tensors (`gdp_db`, `idx_wq_b`, `idx_wk`, BF16 MoE routers) and all MXFP4 routed experts lossless. Optional 6.0 bpw or 4.0 bpw EXL3 `lm_head` variants cut active per-token weight traffic from `5.44 GB/tok` down to `3.59`, `3.36`, or `3.16 GB/tok` (`-34.0%` to `-41.9%`).
- **Community credit:** Inspired by [@0xBakeer](https://x.com/0xBakeer)'s 4-bit trunk bandwidth breakdown and `48.9 tok/s` single-Spark plain decode projection, which all three calibrated overlays beat live on 1x DGX Spark GB10 (`53.6` / `56.4` / `59.3 tok/s` plain, up to `81.9 tok/s` MTP-3 at 8K and `94.8 tok/s` at 89K context).

## Artifacts & SHA-256 Checksums

| File | Role | Size (bytes) | Active Traffic | 262K-Way Mean KL | SHA-256 |
|---|---|---:|---:|---:|---|
| `NemoChonk-Nano-95B-A7B-Preview.basalt` | Lossless base pack (required) | `61,918,589,327` (`61.92 GB`) | `5.44 GB/tok` | `0.0000` (ref) | `7588a5375e0783a0f781ad0c5420c9f14c2156c8bb26ce5c449882dd6753ebe5` |
| `nemochonk_trunk_exl3_4.0bpw.ncto` | 4.0 bpw trunk + lossless MXFP8 `lm_head` | `1,699,053,888` (`1.70 GB`) | `3.59 GB/tok` (`-34.0%`) | `0.0088` (`98.05%` top-1) | `c659bd3ca390f64f0adc88deea6b5265b8f94ff2096732a45161ec93efbf0cf1` |
| `nemochonk_trunk_4.0bpw_head_6.0bpw.ncto` | 4.0 bpw trunk + 6.0 bpw EXL3 `lm_head` (recommended) | `2,303,564,288` (`2.30 GB`) | `3.36 GB/tok` (`-38.2%`) | `0.0099` (`98.05%` top-1) | `b2170234e54cf60b9c4bea557472296ad97e44eff5c23a1bf617c7ebcb8eebca` |
| `nemochonk_trunk_4.0bpw_head_4.0bpw.ncto` | 4.0 bpw trunk + 4.0 bpw EXL3 `lm_head` (max speed) | `2,102,237,696` (`2.10 GB`) | `3.16 GB/tok` (`-41.9%`) | `0.0124` (`95.70%` top-1) | `c1e0ab86e4751b5d112837cfb2f3559a8899089ac9eedb3022cfe1006b52c985` |
| `quant_summary.json` | Per-tensor EXL3 calibration proxy error summary | `11,551` (`11.6 KB`) | - | mean `0.001672` | `c613638bdd1d317a0114d83f0e5c362e5f14b741c35892f84224d19ab3b4d1a2` |

All three overlays achieve `100.00%` top-5 inclusion (both directions) across 8 held-out multi-domain prompts (256 full-vocab 262,144-way continuation steps) and exact 128K needle retrieval (`8492-ALPHA-9173` on token 1).

## Live Verified Speeds (Engine Commit `35e0a5594`, Paired ABBA 8K Context)

All numbers measured on warm 8,192-token prompts, 400 generated tokens, `--no-prefix-cache --prompt-cache 0`, `temperature=0`, 100% resident in VRAM/UMA.

### 1x NVIDIA DGX Spark (GB10 `sm_121a`, 128 GB UMA, 273 GB/s LPDDR5X)

| Configuration | MTP-3 `c=1` (8K) | Plain `c=1` (8K) | Pure Decode `c=4` (MTP-3 / Plain) | 89K Context (128K Needle) |
|---|---:|---:|---:|---:|
| Lossless MXFP8 (no overlay) | `62.6 tok/s` | `38.9 tok/s` | `133.8` / `109.0 tok/s` | PASS (`69.6 tok/s`) |
| 4.0 bpw trunk + MXFP8 head | **`79.8 tok/s`** (`+27.6%`) | **`53.6 tok/s`** (`+37.7%`) | `148.1` / `142.5 tok/s` | PASS (`61.0 tok/s`) |
| 4.0 bpw trunk + 6.0 bpw head | **`81.6 tok/s`** (`+30.4%`) | **`56.4 tok/s`** (`+44.9%`) | `149.6` / **`149.9 tok/s`** | PASS (`60.5 tok/s`) |
| 4.0 bpw trunk + 4.0 bpw head | **`81.9 tok/s`** (`+30.8%`) | **`59.3 tok/s`** (`+52.2%`) | **`155.9`** / `143.2 tok/s` | PASS (**`94.8 tok/s`**) |

### 1x NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, `sm_120a`, 600 W)

| Configuration | MTP-3 `c=1` (8K) | Plain `c=1` (8K) | Pure Decode `c=4` (MTP-3 / Plain) | 89K Context (128K Needle) |
|---|---:|---:|---:|---:|
| Lossless MXFP8 (no overlay) | `268.8 tok/s` | `201.4 tok/s` | `572.4` / `480.3 tok/s` | PASS |
| 4.0 bpw trunk + MXFP8 head | **`287.3 tok/s`** | **`219.5 tok/s`** | **`597.7`** / `535.0 tok/s` | PASS (`220.5 tok/s`) |
| 4.0 bpw trunk + 6.0 bpw head | **`291.1 tok/s`** | **`225.7 tok/s`** | `583.7` / **`547.6 tok/s`** | PASS (**`289.2 tok/s`**) |
| 4.0 bpw trunk + 4.0 bpw head | **`304.9 tok/s`** | **`231.5 tok/s`** | - | PASS (`237.0 tok/s`) |

## Quick Download & Launch

```bash
mkdir -p ./weights
# 1. Base lossless pack (61.92 GB)
hf download aktor-lab/NemoChonk-Nano-95B-A7B-Basalt NemoChonk-Nano-95B-A7B-Preview.basalt --local-dir ./weights

# 2. Recommended calibrated overlay (4-bit trunk + 6-bit head, 2.30 GB)
hf download aktor-lab/NemoChonk-Nano-95B-A7B-Basalt nemochonk_trunk_4.0bpw_head_6.0bpw.ncto --local-dir ./weights

# 3. Verify SHA-256 checksums
printf '%s\n' \
  "7588a5375e0783a0f781ad0c5420c9f14c2156c8bb26ce5c449882dd6753ebe5  ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt" \
  "b2170234e54cf60b9c4bea557472296ad97e44eff5c23a1bf617c7ebcb8eebca  ./weights/nemochonk_trunk_4.0bpw_head_6.0bpw.ncto" \
  | sha256sum -c -

# 4. Serve with Basalt (commit 3cd95383e on branch nemochonk-nano-95b; text-only default)
./bin/basalt serve ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt \
  --trunk-overlay ./weights/nemochonk_trunk_4.0bpw_head_6.0bpw.ncto \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --draft-lm-head q80-screen --pack-mxfp8-on-load

# 5. Enable in-engine Pixtral CUDA vision (reads 276 bundled BF16 tensors from vision/pixtral; zero re-download, 0 MiB idle VRAM after images_done())
./bin/basalt serve ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt --vision dynamic \
  --trunk-overlay ./weights/nemochonk_trunk_4.0bpw_head_6.0bpw.ncto \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --draft-lm-head q80-screen --pack-mxfp8-on-load
```

Omit `--trunk-overlay` at any time to revert cleanly to lossless MXFP8 mode, and omit `--vision` (`--vision off`) for default text-only serving.

See **[aktor-lab/NemoChonk-95B-Basalt](https://github.com/aktor-lab/NemoChonk-95B-Basalt)** for full step-by-step build, launch, and verification instructions plus sanitized receipts.
