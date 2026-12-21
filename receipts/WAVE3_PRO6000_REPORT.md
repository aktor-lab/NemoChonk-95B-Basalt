# Wave-3 NemoChonk-Nano-95B Verification Report (`c71730144`)

- **Equal Collaborators:** Lasse (`@lasse_ai`) & Niklas Lenz (`@niklaslenz_ai`)
- **Date:** 2026-12-21
- **Engine Repository / Branch:** `https://github.com/aktor-lab/basalt` (`nemochonk-nano-95b`)
- **Published Commit:** `c7173014459eaf43935254e91644e73830ec49f6` (`c71730144`)
- **Prior Public Baseline:** `b95c6b30590298650c3b3be8f969ebb914f315c6` (`b95c6b305`)
- **Overlay Compatibility:** 100% compatible with published `t4h6` (`nemochonk_trunk_4.0bpw_head_6.0bpw.ncto`) and `t4h4` (`nemochonk_trunk_4.0bpw_head_4.0bpw.ncto`) overlays as well as lossless MXFP8 execution.

---

## 1. Wave-3 Changes

1. **Track 1 - MTP-3 `c=1` Greedy Determinism Fix (`src/models/nemochonk/forward.cpp`, `src/models/nemochonk/kernels/dsa_sparse_mqa.{hpp,cu}`):**
   - Root cause on `b95c6b305`: wall-clock-timed `DraftPolicy` plus default suffix drafting dynamically varied solo verify window width across `T in {1..8}` between runs, hitting five NemoChonk dispatch boundaries that changed reduction/quantization order across `T = 1..8`.
   - Fix: unified trunk `T = 1..8` dispatch when `mtp_depth > 0` across all 5 boundaries:
     1. Trunk MXFP4 MoE `T = 1` routes through the same W4A8 MMA path (`mxfp4_grouped_native_pair`) as `T = 2..8`, while the fixed `B = 1` MTP drafter (`mtp.0.`) stays on exact W4A16.
     2. Trunk MXFP8 linear `T = 1..4` routes through `mxfp8_planar_mma_bf16` when `mtp_depth > 0` (at `TP = 1`).
     3. Solo DSA sparse MQA attention uses uniform `S = 64` (`s64_db`) or `S = 48` (compact) split-K across `T = 1..8`.
     4. Solo DSA indexer score routes `T = 1` (`seq >= 2048`) to TC `smallt` matching `T = 2..8`.
     5. BF16 linear and router GEMV (`bf16_gemv_{bf16,f32}`) extend from `T <= 4` to `T <= 8`.
   - Also guarded `finish_moe_routed` with `!(d.all_vram_fast && fuse_det_rmsnorm_only)` so un-overlaid MXFP8 trunk weights at `T = 2..4` never read uninitialized `y_lat_accum_`.
   - `Plain c=1` (`mtp_depth == 0`) stays 100% untouched and bitwise identical to prior builds (`0 / 2,560` Plain greedy mismatches vs `301ef7153`).
2. **Track 2 - Batched DSA `shared16` Split-K MQA & TC `smallt` Indexer (`src/models/nemochonk/kernels/dsa_sparse_mqa.{hpp,cu}`):**
   - Added thin batched wrappers reusing the shared-16-Q-head double-buffered split-K stage (`S = 32` for `T <= 16`, `S = 16` for `T = 17..32`, `S = 8` for `T = 33..64`), cutting KV reads 16x per tile while fitting inside the existing 512 split slots per head (`0 B` extra VRAM, `0` to `-38 MiB` measured delta).
   - Added batched TC E4M3 `smallt` indexer score wrapper (`dsa_indexer_score_smallt_batch_kernel`) with a uniform CTA `__syncthreads()` between `off += 4` iterations when `n_tok > 4`.
   - Raised the `split_scratch` contract floor to `512` split slots per head across `dsa_sparse_mqa.hpp`, `forward.cpp`, and `gpu_parity_test.cpp`.
3. **Sanitizer Hardening (`dsa_sparse_mqa.cu`, `exl3_lmhead_screen.cu`):**
   - Eliminated shared-memory WAR/WAW races and stale L1 cross-CTA reads caught by `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`) in `dsa_indexer_topk_stage`, `dsa_indexer_topk_emit_p2_stage` (per-thread `tie_full` register, `__ldcg` on cross-CTA `dst` reads, and uniform barriers), and `select_top_blocks_stage` (hoisted `*s_need` load before CTA barriers).

---

## 2. Determinism & Verification Gates

| Gate | Description | Result |
|---|---|---|
| Repo Hygiene | `check_cu_includes.sh`, `check_model_layering.py`, `check_platform_boundary.sh`, `check_stderr_logging.sh` | **PASS (4/4)** |
| CPU CTests (`sm_120a` & `sm_121a`) | `nemochonk_pack_test`, `nemochonk_tp2_math_test`, `nemochonk_cpu_offload_oracle_test`, `nemochonk_overlay_test`, `exl3_cpu_parity` | **PASS (5/5 on both architectures)** |
| `cuda-xray check` | `dsa_sparse_mqa.cu` (34 entries) & `exl3_lmhead_screen.cu` (15 entries), `sm_120a -> sm_121a` | **PASS (`GO_TO_GPU`, `0/0 B` spills, `VERIFIED_LITMUS_CLEAN`, `PORTABLE`)** |
| GPU Parity Test | `nemochonk_gpu_parity_test --self-contained` (`T=1..8` bit-invariance + batched `S=32`/`S=16`/TC indexer + `n_tok={8,5,7,6}`) | **PASS (`inv(1v4)=0`, `inv(1v8)=0`, `inv(8v16)=0`, `inv(18v32)=0`, `idx_diffs=0`, `wide_bit_diffs=0`)** |
| `compute-sanitizer` | `memcheck` (3.55 s), `racecheck` (163.27 s), `synccheck` (2.87 s) on `nemochonk_gpu_parity_test --self-contained` | **PASS (`0` errors, `0` hazards across all 3 tools)** |
| Determinism Gate | 8-domain suite (`1,280` tok/overlay, same-proc & cross-proc, `--no-mtp-adaptive` & adaptive) + batched `c=4/8/16` + Plain vs `301ef7153` | **PASS (`0` mismatches across all checks; `0/2,560` Plain vs `301ef7153`)** |
| `128K` Needle | `8492-ALPHA-9173` on `t4h6` (`361.99 tok/s`) & `t4h4` (`375.29 tok/s`) | **PASS (both found, exact SHA match vs Wave-2)** |
| Paired 8K ABBA | 14 cells (`A1 -> B1 -> B2 -> A2`, `600 W`, `kv=16384`) vs Wave-2 `b95c6b305` + 2-cell post-fix sanity ABBA | **PASS (`B1==B2` on `14/14` cells; `+1.67%` to `+7.12%` across all 10 batched cells)** |

### Determinism Breakdown

| Overlay | Plain vs `301ef7153` | Plain same / cross | MTP-3 (`--no-mtp-adaptive`) same / cross | MTP-3 (adaptive ON) same / cross | Adaptive vs No-Adaptive | Batch `c=4` / `c=8` / `c=16` same & cross | 8-Prompt Mean `tau` (Wave-2 -> Wave-3) |
|---|---|---|---|---|---|---|---|
| `t4h6` | `0 / 1,280` | `0 / 0` | `0 / 0` (was `421 / 22`) | `0 / 0` | `0 / 1,280` | `0/0` (`511`), `0/0` (`1,023`), `0/0` (`2,047`) | `2.334 -> 2.337` |
| `t4h4` | `0 / 1,280` | `0 / 0` | `0 / 0` (was `442 / 166`) | `0 / 0` | `0 / 1,280` | `0/0` (`511`), `0/0` (`1,023`), `0/0` (`2,047`) | `2.275 -> 2.242` |

---

## 3. RTX PRO 6000 Blackwell Paired Palindromic 8K ABBA Benchmarks (600 W)

Hardware: `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`sm_120a`, 97,887 MiB VRAM, 600.00 W power limit, 3,090 MHz SM / 14,001 MHz mem, 100% VRAM resident).
Protocol: 4-slot palindromic ABBA (`A1 -> B1 -> B2 -> A2`), warm 8K prompt, `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`, `temperature=0`.

| Cell | Wave-2 `b95c6b305` tok/s | Wave-3 `c71730144` tok/s | Delta tok/s | Wave-2 `ms/rd` | Wave-3 `ms/rd` | Delta `ms/rd` | Wave-2 `tau` | Wave-3 `tau` | VRAM Delta (MiB) | `A_det` | `B1==B2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `t4h6-PLAIN-c1` | `287.19` | `286.30` | `-0.31%` | `3.482` | `3.493` | `+0.30%` | `1.000` | `1.000` | `+0` | True | **True** |
| `t4h6-MTP3-c1` | `411.37` | `396.35` | `-3.65%` *(1)* | `6.013` | **`5.852`** | **`-2.67%`** | `2.473` | `2.320` | `-34` | **False** | **True** |
| `t4h6-MTP3-c4` | `716.98` | **`755.98`** | **`+5.44%`** | `7.858` | **`7.507`** | **`-4.47%`** | `1.441` | `1.434` | `-30` | True | **True** |
| `t4h6-PLAIN-c8` | `1,155.46` | **`1,188.62`** | **`+2.87%`** | `6.924` | **`6.730`** | **`-2.79%`** | `1.000` | `1.000` | `-32` | True | **True** |
| `t4h6-MTP3-c8` | `1,045.18` | **`1,077.01`** | **`+3.04%`** | `10.899` | **`10.462`** | **`-4.01%`** | `1.444` | `1.455` | `+0` | True | **True** |
| `t4h6-PLAIN-c16` | `1,776.71` | **`1,841.15`** | **`+3.63%`** | `9.006` | **`8.690`** | **`-3.51%`** | `1.000` | `1.000` | `+0` | True | **True** |
| `t4h6-MTP3-c16` | `1,452.26` | **`1,522.01`** | **`+4.80%`** | `15.409` | **`14.732`** | **`-4.39%`** | `1.439` | `1.449` | `-4` | True | **True** |
| `t4h4-PLAIN-c1` | `287.33` | `287.68` | `+0.12%` | `3.480` | `3.476` | `-0.11%` | `1.000` | `1.000` | `+0` | True | **True** |
| `t4h4-MTP3-c1` | `415.60` | **`419.52`** | **`+0.94%`** | `6.055` | **`6.039`** | **`-0.26%`** | `2.516` | `2.534` | `-32` | **False** | **True** |
| `t4h4-MTP3-c4` | `746.34` | **`759.13`** | **`+1.71%`** | `7.712` | **`7.529`** | **`-2.37%`** | `1.455` | `1.439` | `-38` | True | **True** |
| `t4h4-PLAIN-c8` | `1,222.99` | **`1,310.06`** | **`+7.12%`** | `6.541` | **`6.107`** | **`-6.65%`** | `1.000` | `1.000` | `-32` | True | **True** |
| `t4h4-MTP3-c8` | `1,124.99` | **`1,143.79`** | **`+1.67%`** | `10.233` | **`10.063`** | **`-1.65%`** | `1.449` | `1.449` | `-4` | True | **True** |
| `t4h4-PLAIN-c16` | `1,869.43` | **`1,936.91`** | **`+3.61%`** | `8.558` | **`8.261`** | **`-3.48%`** | `1.000` | `1.000` | `+0` | True | **True** |
| `t4h4-MTP3-c16` | `1,498.34` | **`1,567.87`** | **`+4.64%`** | `14.935` | **`14.273`** | **`-4.43%`** | `1.450` | `1.448` | `+4` | True | **True** |

### Post-Sanitizer-Fix Sanity ABBA Confirmation (vs Wave-2 `b95c6b305`, 600 W)

| Cell | Wave-2 tok/s (`ms/rd`) | Wave-3 Post-Fix tok/s (`ms/rd`) | Delta tok/s | Delta `ms/rd` | VRAM Delta | `B1==B2` |
|---|---:|---:|---:|---:|---:|:---:|
| `t4h6-MTP3-c16` | `1,443.57` (`15.502`) | **`1,535.28` (`14.627`)** | **`+6.35%`** | **`-5.65%`** | `-6 MiB` | **True** |
| `t4h4-PLAIN-c8` | `1,220.72` (`6.553`) | **`1,306.37` (`6.124`)** | **`+7.02%`** | **`-6.55%`** | `-32 MiB` | **True** |

### Kernel Attribution (`nsys`, Wave-2 -> Wave-3)

| Profile | Kernel (Before -> After) | Avg Before (us) | Avg After (us) | Speedup | Per-Round Saving (8 DSA Layers) |
|---|---|---:|---:|---:|---:|
| `t4h6_mtp3_c1` | `shared16_s48/s32/s24` (`T=2/3/8`) -> `shared16_s64_db` (`T=2/3/8`) | `12.99 / 18.29 / 34.82` | **`9.81 / 12.81 / 20.54`** | `1.32x - 1.70x` | `-25` to `-114 us/rd` |
| `t4h6_mtp3_c8` | `dsa_sparse_mqa_splitk_batch` -> `dsa_sparse_mqa_shared16_s32_db_batch` | `67.12` | **`38.73`** | **`1.73x`** | **`-227 us/rd`** |
| `t4h6_mtp3_c8` | `dsa_indexer_score_batch` -> `dsa_indexer_score_smallt_batch` | `23.15` | **`12.22`** | **`1.89x`** | **`-87 us/rd`** |
| `t4h6_mtp3_c16` | `dsa_sparse_mqa_splitk_batch` -> `dsa_sparse_mqa_shared16_s16_db_batch` | `131.77` | **`77.67`** | **`1.70x`** | **`-433 us/rd`** |
| `t4h6_mtp3_c16` | `dsa_indexer_score_batch` -> `dsa_indexer_score_smallt_batch` | `46.01` | **`21.96`** | **`2.10x`** | **`-192 us/rd`** |

---

## 4. Honest Disclosures

1. **Single-prompt `t4h6-MTP3-c1` `tok/s` shift (`(1)`):** Unifying `T = 1` trunk verify from W4A16 to W4A8 MMA resolved the non-deterministic Wave-2 baseline (`A_det=False`) onto a deterministic continuation with lower single-prompt `tau` (`2.473 -> 2.320`), shifting single-prompt `tok/s` by `-3.65%` even though per-round step latency improved **`-2.67%`** (`6.013 -> 5.852 ms/rd`). Across the 8-domain evaluation suite, mean `tau` is flat (`2.334 -> 2.337` on `t4h6`), and `t4h4-MTP3-c1` improved both `ms/rd` (`-0.26%`) and `tok/s` (`+0.94%`, `tau 2.516 -> 2.534`).
2. **Expected batched SHA change vs Wave-2:** Replacing `splitk_s8` + scalar indexer with `shared16_s32/s16` + TC E4M3 indexer changes FP32 online-softmax reduction order by `<= 2.44e-4` (BF16 1 ULP vs exact solo reference, `idx_max = 0.00e+00`); all batched cells are 100% self-deterministic (`B1 == B2`, `0` same-proc and cross-proc mismatches). `Plain c=1` retains exact SHA match (`0 / 2,560` vs `301ef7153`).
3. **1x DGX Spark (`sm_121a`) live rerun status:** CPU-only `sm_121a` CUDA compilation, `5/5` CPU CTests, and `sm_120a -> sm_121a` static portability checks (`0/0 B` spills) passed; a live 1x DGX Spark benchmark rerun for `301ef7153` / `b95c6b305` / `c71730144` remains pending. All live 1x DGX Spark numbers in this repository remain measured on `35e0a5594`.
