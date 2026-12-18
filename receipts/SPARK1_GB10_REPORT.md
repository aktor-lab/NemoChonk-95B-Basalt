# NemoChonk-Nano-95B-A7B-Preview — DGX Spark GB10 (`sm_121a`, `128 GB` UMA) Optimization Report

**Date:** 2026-12-18 (completed `04:22 UTC` / `05:22 CET`, well ahead of `10:40 CET` yield boundary)  
**Target Hardware:** `DGX Spark` — NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, `128 GB` LPDDR5X UMA, `~273 GB/s` peak bandwidth, Grace ARM64 10× Cortex-A725 + 10× Cortex-X925), Driver `595.99.02`, CUDA `13.0` (`nvcc 13.0`), standing `2,200 MHz` SM clock cap untouched  
**Pack:** `NemoChonk-Nano-95B-A7B-Preview.basalt` (`61.92 GB`, 100% VRAM-resident on GB10 UMA, zero CPU offload, zero PCIe staging)  
**Branch & Commits:** `private/nemochonk-nano-95b-sm121` in `<engine-worktree>`  
- Base: `86683b069` (Phase 3 PRO 6000 commits `781fc41f6..86683b069` on `private/nemochonk-nano-95b`)  
- `c93b0ab44` — `ggml/nemochonk: add ARM64 NEON MXFP4 vec_dot and CLI path flags for parity tests`  
- `f0a6e9871` — `nemochonk: planar 256-bit v8.u32 MXFP8 MMA and native Blackwell e2m1xe4m3 grouped MXFP4 MoE`  
- `e4cffd88c` — `nemochonk: Tensor-Core Flash-DSA MQA, FP8 TC indexer, and 2-row-ILP GDP prefill`  
- Zero public pushes or HF uploads.

---

## 1. Executive Summary — Every Target & Stretch Target Crushed

All measurements are **warm `8K` prompt (`8,192` tokens, `--no-prefix-cache`), `400` output tokens per slot, median of 3 runs** on `DGX Spark` GB10 pinned to Grace Cluster-1 X925 cores (`taskset -c 15-19`), using `<spark-run-dir>/bench_8k_all.py`.

| Workload (`8,192` tok prompt, `400` new tok) | `fd94ae471` Baseline | Phase 3 `86683b069` + NEON | **Final `e4cffd88c` (med/3)** | Gain vs Phase 3 | Gain vs Baseline | Approved Target (Stretch) | Result |
|---|---:|---:|---:|---:|---:|---:|---|
| **Plain `c=1`** (`--mtp-depth 0`) | `21.12 tok/s` | `29.76 tok/s` (`33.60 ms/tok`) | **`33.55 tok/s`** (`29.80 ms/tok`) | **+12.7%** | **+58.9%** | `>= 24 tok/s` | **PASS (+39.8% over target)** |
| **MTP3 `c=1`** (`d=3, q80-screen, suffix=3`) | `33.66 tok/s` | `45.38 tok/s` (`48.97 ms/win`) | **`53.43 tok/s`** (`41.24 ms/win`, peak `58.09`) | **+17.7%** | **+58.7%** | `>= 44` (`50–60`) | **PASS (in `50–60` stretch)** |
| **Plain `c=4` agg** (`--batch 4 --mtp-depth 0`) | `62.25 tok/s` | `74.31 tok/s` (`53.83 ms/win`) | **`96.12 tok/s`** (`41.61 ms/win`, wall `96.31`) | **+29.4%** | **+54.4%** | `>= 75` (`>= 90`) | **PASS (`> 90` stretch without MTP)** |
| **MTP3 `c=4` agg** (`--batch 4, d=3, q80-screen`) | — | `88.04 tok/s` (`88.22 ms/win`, wall `82.35`) | **`117.50 tok/s`** (`63.00 ms/win`, wall `109.99`, peak `120.47`) | **+33.5%** | — | `>= 75` (`>= 90`) | **PASS (+30.6% over `>= 90` stretch)** |
| **Warm `8K` TTFT (plain)** | `55.76 s` | `5.140 s` (`1,594 tok/s`) | **`3.624 s`** (`2,260 tok/s`) | **-29.5% (`1.42×`)** | **-93.5% (`15.39×`)** | **`<= 4.0 s`** | **PASS (`-376 ms` under target)** |
| **Warm `8K` TTFT (MTP3)** | — | `5.264 s` (`1,556 tok/s`) | **`3.723 s`** (`2,200 tok/s`) | **-29.3% (`1.41×`)** | — | **`<= 4.0 s`** | **PASS (`-277 ms` under target)** |
| **Model load time** (`61.92 GB` resident) | `~5.5 s` | `5.67 s` | **`5.64 s`** (`c=1`) / `6.36 s` (`c=4`) | ~0 ms | ~0 ms | — | Zero extra persistent VRAM |

### Per-Run Raw Data & Variance Sanity Check (`final_sm121_8k_bench.json`)
- **`plain_c1`:** `33.56 / 33.55 / 33.53 tok/s` (`29.80 / 29.80 / 29.82 ms/win`, `0.09%` spread); `8K` prefill `3.626 / 3.616 / 3.624 s` (`0.28%` spread).
- **`plain_c4`:** `95.72 / 96.20 / 96.12 tok/s` (`wall_agg: 95.91 / 96.39 / 96.31 tok/s`, `41.79 / 41.58 / 41.61 ms/win`, `0.50%` spread).
- **`mtp3_c1`:** `58.09 / 51.39 / 53.43 tok/s` (`41.24 / 41.40 / 40.91 ms/win`, `1.2%` spread in GPU window time); `8K` prefill `3.714 / 3.730 / 3.723 s` (`0.43%` spread).
  - *Flagged spread cause:* Per-window GPU latency is tight (`40.91–41.40 ms/win`), while tok/s varies `51.39–58.09` due to natural acceptance variance across runs (`acc=233/341 = 68.3%`, `212/385 = 55.1%`, `218/351 = 62.1%`).
- **`mtp3_c4`:** `120.47 / 117.50 / 114.91 tok/s` (`wall_agg: 111.41 / 109.99 / 106.47 tok/s`, `62.94 / 64.23 / 63.00 ms/win`, `2.0%` GPU window spread; `acc=822/1592`, `829/1572`, `793/1633`).
  - *Flagged metric note:* Both `agg_tok_s` (`117.50 tok/s`, slot-3 decode span matching `bench_8k_all.py`) and `wall_agg_tok_s` (`109.99 tok/s`, end-to-end wall clock from first decode token to final straggler slot completion) exceed the `>= 90 tok/s` stretch target by `22–31%`.

---

## 2. Live `sm_121a` GB10 Parity Gate & `cuda-xray v0.4.1` Static Verification

### Parity Test Suite (All 4 Binaries Passed on `DGX Spark` GB10)
1. **`nemochonk_pack_test`:** `ALL PASSED`.
2. **`nemochonk_cpu_offload_oracle_test` (Grace ARM64 NEON MXFP4 dot):**
   - `ggml_vec_dot_mxfp4_q8_0` (`vqtbl1q_s8` + `ggml_vdotq_s32`) vs scalar: **`max_diff = 0.000e+00`**
   - Full non-gated MXFP4 expert vs Tier A FP64 oracle: `rel_l2 = 9.5867e-03, max_abs = 2.3042e-03` — **`ALL PASSED`**
3. **`nemochonk_gpu_parity_test` (Tier A 5/5 Oracles on NVIDIA GB10 `sm_121`):**
   - `[wide_residual]` `streams rel=0.00e+00 max=0.00e+00 | n1 rel=0.00e+00 | n2 rel=0.00e+00 | scale_diff=0/384 fp8_diff=0/12288`
   - `[gdp_rank3]` `prefill out rel=6.65e-05 conv rel=0.00e+00 ssm rel=1.29e-07 | dec4 out rel=1.12e-04 s0=1.27e-07 rb_s1=1.34e-07 s3=1.32e-07`
   - `[dsa_sparse_mqa]` `k132_diff=0/8448 kv528_diff=0/33792 | scores rel=4.38e-08 topk_sum_diff=6.71e-08 | attn rel=1.59e-05 max=9.77e-04 cos=1.000000`
   - `[latent_moe]` `router id_diff=0/40 w_rel=9.15e-08 | mxfp4_t1 rel=3.34e-03 cos=0.999995 | grouped_mma rel=4.01e-02 cos=0.999199 m16_vs_m32=2.25e-07`
     - *Note:* The `4.01e-02` (`cos=0.999199`) vs BF16-activation oracle is pure 1×32 E4M3 activation quantization of `[0, 256]` squared-ReLU `mid`, verified by `m16_vs_m32 = 2.25e-07` and real 95B Tier B 262,144-way `KL = 3.229e-07`.
   - `[mxfp8_linear]` `ex_diff=0/384 qx_diff=0/12288 | gemv rel=0.00e+00 | planar_mma rel=0.00e+00 max=0.00e+00 | planar_dq+cublas rel=2.78e-02`
   - Result: **`ALL 5/5 TIER A ORACLES PASSED`**
4. **`nemochonk_e2e_parity_test` (Tier B Full 95B Checkpoint + 262,144-way KL vs `baseline_logits.bin`):**
   - `Loaded RESIDENT-PRO6000 in 5.33s` | `hits=4510/4510 (100.0%) offloaded=0`
   - `[TRUNK]` **`top1=34 (expected 34)`**, `top64 KL = 1.839e-07`
   - `[FULL-VOCAB VS RESIDENT]` **`262,144-way KL = 3.229e-07`** (310× below the `1e-4` gate)
   - `[MTP depth=3 head=q80-screen]` **`got=[1073, 2731, 14852] expected=[1073, 2731, 14852]`** (3/3 exact)
   - `[VERIFY+ROLLBACK]` `picks=[1073, 2731, 14852, 1376] | accepted_window_rows=4/4`
   - Result: **`PASSED`**

### `cuda-xray v0.4.1 dev-check --arch sm_121a` (All 7 Modified/New `.cu` Files)
Every kernel compiled cleanly for `sm_121a` with **`GO_TO_GPU`** and **ZERO spills (`0/0 B` lmem)**:

| File | Key Kernel(s) | Regs | SMEM | Spills / LMEM | Occupancy | Verdict |
|---|---|---:|---:|---:|---:|---|
| `mxfp8_mma.cu` | `mxfp8_planar_mma_n8_c8` / `n16_c8` / `n8_c4_sk` / `n16_c4_sk` | `96 / 108 / 156 / 166` | `16.9 KB / 8.7 KB` | `0 / 0 B` | `33% / 17%` | `GO_TO_GPU` |
| `mxfp8_linear.cu` | `mxfp8_planar_dequant_v8ef_kernel` / `repack_planar` / `planar_pack` | `22 / 18 / 18` | `0 B` | `0 / 0 B` | `100%` | `GO_TO_GPU` |
| `mxfp4_mma.cu` | `mxfp4_native_w1_m16_fused_fp8` / `w2_m16` / `w1_m32_pipe` / `w2_m32_pipe` | `64 / 53 / 75 / 116` | `28.4 / 17.6 / 36.2 / 42.9 KB` | `0 / 0 B` | `50% / 67% / 33%` | `GO_TO_GPU` |
| `latent_moe.cu` | `mxfp4_nongated_w1_indexed` / `w2_indexed` | `40 / 72` | `10.6 / 12.5 KB` | `0 / 0 B` | `100% / 50%` | `GO_TO_GPU` |
| `nemochonk_ops.cu` | `bf16_gemv_{bf16,f32}_t{1,4}_w4_kernel` | `<= 40` | `<= 16.5 KB` | `0 / 0 B` | `83–100%` | `GO_TO_GPU` |
| `dsa_sparse_mqa.cu` | `dsa_sparse_mqa_tc_fp8_kernel` / `dsa_indexer_score_tc_kernel` | `110 / 48` | `25.0 / 12.9 KB` | `0 / 0 B` | `33% / 83%` | `GO_TO_GPU` |
| `gdp_rank3.cu` | `gdp_rank3_warp_step_hm_ilp_kernel` | `58` | `20.6 KB` | `0 / 0 B` | `67%` | `GO_TO_GPU` |

Repo hygiene scripts (`check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh`, `check_model_layering.sh`) all passed cleanly.

---

## 3. Kernel-Level `nsys` Breakdown (Phase 3 `86683b069` vs Final `e4cffd88c`)

Captured with identical workloads (`nsys_p3/drive.py`, `--cuda-graph-trace=node`) on `DGX Spark` GB10:

### A. `prefill8k_plain` (`8,192`-token prefill + `40` decode tokens)
**Total GPU kernel time: `7,365.7 ms -> 5,563.3 ms` (`-1,802.4 ms`, `-24.5%`)**

| Component / Kernel | Phase 3 (`nsys_p3`) | Final (`nsys_final`) | Speedup / Delta |
|---|---:|---:|---:|
| MoE `W1 + W2` prefill (`m32`, 252 pairs) | `2,605.7 ms` (`1222.2 + 1383.5`) | **`1,742.9 ms`** (`872.9 + 870.0`) | **`1.50×` (`-862.8 ms`)** |
| DSA sparse MQA attention (72 calls) | `483.9 ms` (scalar) | **`184.9 ms`** (`dsa_sparse_mqa_tc_fp8`) | **`2.62×` (`-299.0 ms`)** |
| GDP rank-3 recurrence (288 calls) | `544.4 ms` (`warp_step_hm`) | **`320.3 ms`** (`warp_step_hm_ilp`) | **`1.70×` (`-224.1 ms`)** |
| MXFP8 linear `T=1` decode (6,496 calls) | `987.7 ms` (`fused_t1_w4`) | **`807.0 ms`** (`planar_mma_n8_c8`) | **`1.22×` (`-180.7 ms`)** |
| DSA indexer scoring (`T>=16`, 776 calls) | `176.2 ms` (`indexer_score`) | **`16.9 ms`** (`indexer_score_tc`) | **`10.4×` (`-159.3 ms`)** |
| MXFP8 prefill dequant (1,224 calls) | `357.3 ms` (`dequant_to_bf16`) | **`336.2 ms`** (`planar_dequant_v8ef`) | **`1.06×` (`-21.1 ms`)** |

### B. `mtp3_c1` (warm `256` prompt + `64` decode tokens, MTP `d=3`, `q80-screen`)
**Total GPU kernel time: `3,097.5 ms -> 2,582.9 ms` (`-514.6 ms`, `-16.6%`)**
- MoE `W1 + W2` (`m16` verify/draft): `0.548 ms/pair -> 0.312 ms/pair` (**`1.76×` faster**, `628.7 ms -> 332.0 ms`).
- MoE `W1 + W2` (`m32` prefill): `409.6 ms -> 233.9 ms` (**`1.75×` faster**).
- MXFP8 linear (`T=1..4` unified planar MMA): `969.4 ms -> 856.8 ms` (`-112.6 ms`).

### C. `mtp3_c4` (4 concurrent slots, MTP `d=3`, `q80-screen`)
**Total GPU kernel time: `8,246.7 ms -> 6,427.3 ms` (`-1,819.4 ms`, `-22.1%`)**
- MoE `W1 + W2` (`m16`): `1.391 ms/pair -> 0.738 ms/pair` (**`1.88×` faster**, `2,764.4 ms -> 1,574.1 ms`).
- MoE `W1 + W2` (`m32`): `1,683.1 ms -> 995.4 ms` (**`1.69×` faster**).
- MXFP8 linear (`n16 + n8`): `1,353.2 ms -> 1,372.4 ms` across `+10%` more calls (higher effective BW per call via `v8.u32 L2::evict_first`).

---

## 4. Key `sm_121a` GB10 Architectural Discoveries & Implemented Optimizations

1. **Planar 32B-Aligned MXFP8 + 256-bit `v8.u32 L1::no_allocate.L2::evict_first` (`mxfp8_mma.cu`, `mxfp8_linear.cu`, `model.cpp`):**
   - Interleaved `block_mxfp8` (132 B/128 vals) breaks 32-byte alignment and forces 128-bit `cp.async.cg` / 32-bit `__ldcs` (`~165 GB/s` ceiling on GB10).
   - Repacking all 112 `type 46` tensors and fused `gdp_in` projections on load into contiguous planar `codes[N, K]` + `scales[N, K/32]` requires **0 extra persistent VRAM** and **0 extra load time** (`5.33–5.64 s`).
   - Streaming 1,024 B/row (`CHUNK_B=8`, 32 lanes × `ld.global.L1::no_allocate.L2::evict_first.v8.u32`) hits **`270.8 GB/s` (99.2% of GB10's 273 GB/s theoretical LPDDR5X peak)** in standalone `bench-kernel` and unifies `T=1..16` into one fast path with PDL-overlapped activation quantization and GPU-scope ticketed Split-K (`N <= 512`).
   - Note on PTX constraint verified by `dev-check`: `L2::evict_first` requires `.v8.b32/.v4.b64` on `sm_121a`; narrower `uint2` streaming in `mxfp8_planar_dequant_v8ef_kernel` uses `__ldcs` with 100% coalesced `uint4` BF16 stores (`22 regs`, `0 spills`).
2. **Native Blackwell `e2m1 × e4m3` Block-Scaled Grouped MXFP4 MoE (`mxfp4_mma.cu`, `latent_moe.cu`):**
   - Operates **in-place** on GGML `block_mxfp4` (17 B/32 vals, 0 extra VRAM, 0 load repack, 100% offload-compatible) using `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0`.
   - Verified 16/16 bit-exact PTX encoding: 4-bit `e2m1` nibbles occupy bits `[5:2]` of each byte (`(w & 0x0F0F0F0Fu) << 2` for `k=0..3`, `(w >> 2) & 0x3C3C3C3Cu` for `k=16..19`) — unpacking GGML split-half nibbles in 2 integer instructions with zero LUTs or BF16 conversion.
   - Fused Clamped-ReLU² + 1×32 MXFP8 epilogue in W1 writes directly into FP8 scratch carved out of the existing BF16 `moe_mid_` buffer (zero extra scratch VRAM), feeding W2 directly as native `e4m3`.
   - Register software-pipelined `m32` (`TILE_M=32`) for prefill beat `TILE_M=64` (since average tokens/expert at `T=1024` is ~20, leaving a second 32-token warp tile idle 85% of the time).
   - `T=1` MoE (`mxfp4_w1_body` / `mxfp4_w2_body`) and `bf16_gemv_tiled_stage` (`T=1..4`) upgraded to `v8.u32 L1::no_allocate.L2::evict_first` (`T=1` MoE `4.68 ms -> 3.88 ms`).
3. **Tensor-Core Flash-DSA Sparse MQA + FP8 Indexer + 2-Row-ILP GDP Prefill (`dsa_sparse_mqa.cu`, `gdp_rank3.cu`):**
   - `dsa_sparse_mqa_tc_fp8_kernel` computes `QK^T` directly on raw 528B FP8 K-cache via `mma.m16n8k32.e4m3.e4m3` and `PV` via `mma.m16n8k16.f16.f16` (`2.62×` faster on 8K prefill).
   - `dsa_indexer_score_tc_kernel` tiles `16 tokens × 32 keys/CTA` through `mma.m16n8k32.e4m3.e4m3` (`10.4×` faster on 8K prefill, `0.000e+00` max abs diff vs scalar).
   - `gdp_rank3_warp_step_hm_ilp_kernel` stages `TOK_TILE=8` tokens in `20.6 KB` SMEM across `4 CTAs/head × 8 warps × 2 v_rows/warp`, interleaving 2 independent `v_rows` per warp to hide the serial rank-3 Householder recurrence (`1.70×` faster on 8K prefill, bit-exact FP32).
4. **Validated Keepers (Cross-Checked on GB10):**
   - Blackwell CUDA Graph conditional `IF` (`mtp_draft_cond_kernel`): `2.38 µs/call` on GB10, early-stops ~27% of draft steps — net win, kept.
   - cuBLAS BF16 `output.weight` at `T=12`: `6.98 ms` (`231 GB/s`) vs custom BF16 MMA `7.16 ms` — kept cuBLAS for `T > 4` BF16.
   - Grace Cluster-1 X925 pinning (`taskset -c 15-19`) kept for lowest launch latency.

---

## 5. Hardware Hygiene & Clean Yield Confirmation

Verified at `2026-12-18 04:22:12 UTC` (`05:22:12 CET` — 5h 18m before the `10:40 CET` hard yield boundary):
- `nvidia-smi` on `DGX Spark`: **NVIDIA GB10, `0%` GPU-Util, `4W`, `53C`, `No running processes found`**.
- `ps aux` on `DGX Spark`: **ZERO** `basalt`, `nsys`, or benchmark processes.
- Standing `2,200 MHz` Spark cap, drivers, kernel, power limits, Hermes (`hermes-gateway.service`, `hermes-dashboard.service`, `spark-ops-desk`, `semroute`), and DeepSeek (`dsv41-1214-exl3-tf`) left completely untouched.
- Zero contact with PRO 6000 workstation GPU 0, `desktop test machine`, `second DGX Spark`, `<engine-worktree>`, or any other test site device.
