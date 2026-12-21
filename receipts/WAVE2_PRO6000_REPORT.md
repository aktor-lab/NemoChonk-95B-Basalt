# Wave-2 NemoChonk-Nano-95B Verification Report (`b95c6b305`)

- **Equal Collaborators:** Lasse (`@lasse_ai`) & Niklas Lenz (`@niklaslenz_ai`)
- **Date:** 2026-12-21
- **Engine Repository / Branch:** `https://github.com/aktor-lab/basalt` (`nemochonk-nano-95b`)
- **Published Commit:** `b95c6b30590298650c3b3be8f969ebb914f315c6` (`b95c6b305`)
- **Prior Public Baseline:** `301ef71534202f3920c29d98b69d40d669877648` (`301ef7153`)
- **Overlay Compatibility:** 100% compatible with published `t4h6` (`nemochonk_trunk_4.0bpw_head_6.0bpw.ncto`) and `t4h4` (`nemochonk_trunk_4.0bpw_head_4.0bpw.ncto`) overlays as well as lossless MXFP8 execution.

---

## 1. Wave-2 Optimizations

1. **Lossless 2-Stage 1-Bit Coarse-to-Fine 262,144-Row EXL3 Target LM Head (`src/models/nemochonk/kernels/exl3_lmhead_screen.{hpp,cu}`):**
   - Packs a **108.0 MiB** 1-bit sign + per-128-col FP16 L1-scale shadow at model load time via shared EXL3 block dequantization (`+108` to `+132 MiB` total extra VRAM across `c=1..16` and `128K`, well under the 160 MiB cap).
   - Stage 1 streams 512-col chunks with Blackwell 256-bit `ld.global.L1::no_allocate.L2::evict_first.v8.u32` and `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` to compute per-128-row-block coarse maxima `[T, 2048]` without writing 262K logits.
   - Stage 2 selects the deterministic top-48 blocks per token (`6,144` exact vocab rows/token, `2.34%` of vocab) via a warp-aggregated `__match_any_sync` histogram and zero-atomic packed `(eq << 16) | gt` parallel prefix-sum, deduplicating across tokens into a 64-bit active-token mask (`8.0-10.9 us`).
   - Stage 3 runs bit-identical EXL3 block refinement (`K2=8` and `K2=12`) and exact tie-broken argmax directly into `d_picks_` inside the trunk CUDA Graph.
   - Automatically bypasses to exact full EXL3 logits for non-greedy sampling, explicit logits/logprobs (`r.logits != nullptr`), logit bias, repetition penalties (`penalty_last_n > 0`), `TP > 1`, or `T > 64`, with lazy exact full-logit fallback in `copy_logits()`.
2. **High-Batch `c=16` Draft Q8_0 Screen Fix (`src/kernels/cuda/q80_screen.cu`):**
   - Replaces the 61 KiB dynamic-SMEM 1-CTA/SM `q80_screen_score_batch_dyn_kernel` fallback at `B > 8` with 2-pass static `B <= 8` dispatch (`q80_screen_score_batch_kernel`, bitwise identical), cutting `c=16` draft screening **2.0x** (`742-747 -> 370-373 us/rd`).

---

## 2. RTX PRO 6000 Blackwell Paired Palindromic 8K ABBA Benchmarks (600 W)

Hardware: `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`sm_120a`, 188 SMs, 97,887 MiB VRAM, 600.00 W power limit, 3,090 MHz SM / 14,001 MHz mem, 100% VRAM resident).
Protocol: 4-slot palindromic ABBA (`A1 -> B1 -> B2 -> A2`), warm 8K prompt, `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`, `temperature=0`.

| Cell | Prior `301ef7153` tok/s | Wave-2 `b95c6b305` tok/s | Delta tok/s | Prior `ms/rd` | Wave-2 `ms/rd` | Delta `ms/rd` | Prior `tau` | Wave-2 `tau` | Extra VRAM (MiB) | Exact SHA Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `t4h6-PLAIN-c1` | `264.81` | **`287.71`** | **`+8.65%`** | `3.776` | **`3.476`** | **`-7.96%`** | `1.000` | `1.000` | `+112` | YES |
| `t4h6-MTP3-c1` | `388.36` | **`407.03`** | **`+4.81%`** | `6.290` | **`6.078`** | **`-3.37%`** | `2.444` | `2.472` | `+112` | *(1)* |
| `t4h6-MTP3-c4` | `701.62` | **`710.39`** | **`+1.25%`** | `8.031` | **`7.931`** | **`-1.25%`** | `1.441` | `1.441` | `+118` | YES |
| `t4h6-PLAIN-c8` | `1,114.87` | **`1,155.85`** | **`+3.68%`** | `7.175` | **`6.921`** | **`-3.54%`** | `1.000` | `1.000` | `+116` | YES |
| `t4h6-MTP3-c8` *(2)* | `1,046.46` | **`1,065.71`** | **`+1.84%`** | `10.871` | **`10.648`** | **`-2.05%`** | `1.444` | `1.444` | `+116` | YES |
| `t4h6-PLAIN-c16` | `1,726.36` | **`1,776.06`** | **`+2.88%`** | `9.268` | **`9.009`** | **`-2.79%`** | `1.000` | `1.000` | `+116` | YES |
| `t4h6-MTP3-c16` | `1,368.76` | **`1,440.80`** | **`+5.26%`** | `16.349` | **`15.531`** | **`-5.00%`** | `1.439` | `1.439` | `+120` | YES |
| `t4h4-PLAIN-c1` | `274.15` | **`287.29`** | **`+4.79%`** | `3.647` | **`3.481`** | **`-4.58%`** | `1.000` | `1.000` | `+112` | YES |
| `t4h4-MTP3-c1` | `407.65` | **`407.91`** | **`+0.06%`** *(1)* | `6.361` | **`6.036`** | **`-5.12%`** | `2.591` | `2.462` | `+110` | *(1)* |
| `t4h4-MTP3-c4` | `737.45` | **`745.09`** | **`+1.04%`** | `7.780` | **`7.710`** | **`-0.90%`** | `1.448` | `1.455` | `+116` | YES |
| `t4h4-PLAIN-c8` | `1,195.67` | **`1,223.01`** | **`+2.29%`** | `6.691` | **`6.542`** | **`-2.23%`** | `1.000` | `1.000` | `+116` | YES |
| `t4h4-MTP3-c8` | `1,100.84` | **`1,118.52`** | **`+1.61%`** | `10.401` | **`10.291`** | **`-1.05%`** | `1.454` | `1.454` | `+114` | YES |
| `t4h4-PLAIN-c16` | `1,829.84` | **`1,868.07`** | **`+2.09%`** | `8.744` | **`8.565`** | **`-2.05%`** | `1.000` | `1.000` | `+116` | YES |
| `t4h4-MTP3-c16` | `1,424.83` | **`1,495.30`** | **`+4.95%`** | `15.706` | **`14.965`** | **`-4.71%`** | `1.455` | `1.446` | `+132` | YES |

- **`128K` Needle Retrieval (`8492-ALPHA-9173`):**
  - `t4h6`: **PASS** (`FOUND=True`, `239.76 -> 360.63 tok/s`, `+108 MiB`).
  - `t4h4`: **PASS** (`FOUND=True`, `329.67 -> 340.18 tok/s`, `+108 MiB`, exact SHA match).

---

## 3. Kernel Attribution (`nsys`) & Standalone Recall Audit

| Config | Steady `T` | Prior LM Head + Argmax (us) | Wave-2 2-Stage LM Head (us) | LM Head Speedup | Prior Q8_0 Draft Screen (us) | Wave-2 Q8_0 Draft Screen (us) | Combined Kernel Savings (us/rd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t4h6` Plain `c=1` | 1 | `382.4` | **`111.1`** | **`3.44x`** | - | - | **`-271.3`** |
| `t4h6` MTP-3 `c=8` | 16 | `413.2` | **`142.5`** | **`2.90x`** | `191.0` | `190.8` | **`-270.9`** |
| `t4h6` MTP-3 `c=16` | 32 | `799.6` | **`205.5`** | **`3.89x`** | `742.1` | **`370.1`** | **`-966.1`** |
| `t4h4` Plain `c=1` | 1 | `251.8` | **`107.6`** | **`2.34x`** | - | - | **`-144.2`** |
| `t4h4` MTP-3 `c=8` | 16 | `308.1` | **`137.5`** | **`2.24x`** | `184.9` | `190.1` | **`-165.4`** |
| `t4h4` MTP-3 `c=16` | 32 | `597.2` | **`184.2`** | **`3.24x`** | `747.3` | **`373.0`** | **`-787.3`** |

### Standalone 2-Stage Recall Audit (`2,560` Tokens Across 8 Domains)

| Overlay | Tokens Audited | Median True Block Rank | p90 | p95 | p99 | Worst-Case Rank (of 2,048) | Recall @ `M_blk=48` (Shipped) | Batch-Width Invariance (`T=1` vs `4,8,16,32`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `t4h6` (`K2=12`) | `1,280` | `0` | `1` | `2` | `5` | **`23`** | **`100.0000%` (`0` miss)** | PASS (`0` diffs) |
| `t4h4` (`K2=8`) | `1,280` | `0` | `1` | `2` | `4` | **`17`** | **`100.0000%` (`0` miss)** | PASS (`0` diffs) |

- **End-to-End Plain Greedy Parity:** `0 / 1,280` mismatches on `t4h6` + `0 / 1,280` mismatches on `t4h4` (`0 / 2,560`, `100.0000%` exact across 8 domains).
- **GPU Kernel Parity:** `nemochonk_gpu_parity_test --self-contained` PASS including `exl3_lmhead_screen` (`k2=8` and `k2=12`) exact ref match and batch-width invariance (`0.00e+00`).
- **Static Portability & CPU Verification:** `cuda-xray check` (`sm_120a -> sm_121a`) `GO_TO_GPU`, `0/0 B` local spills, `VERIFIED_LITMUS_CLEAN`, `PORTABLE` on `exl3_lmhead_screen.cu`, `exl3_linear.cu`, and `q80_screen.cu`; `4/4` repo hygiene scripts PASS; CPU-only dual-arch CUDA compile (`sm_120a` and `sm_121a`) and `5/5` CPU CTests PASS on both architectures.

---

## 4. Honest Disclosures

1. **Pre-existing `c=1` MTP-3 greedy self-nondeterminism (`(1)`):** On both `301ef7153` and `b95c6b305`, `c=1` MTP-3 greedy decode can alternate between multiple output SHAs across consecutive runs within the same process (the shipped `301ef7153` baseline itself produced `174 / 1,280` self-mismatches on two consecutive `t4h6` MTP-3 runs across 8 domains). In `t4h4-MTP3-c1`, that pre-existing acceptance-length shift (`tau = 2.591 -> 2.462`) made aggregate `tok/s` read `+0.06%` even though per-round step time improved a clean **`-5.12%`** (`6.361 -> 6.036 ms/rd`). By contrast, Plain greedy (`b95c6b305` vs `301ef7153`) had **`0 / 2,560` mismatches**, and all 12 Plain and batched ABBA cells had `100%` identical `A1 == B1 == B2 == A2` SHAs.
2. **`t4h6-MTP3-c8` confirmation (`(2)`):** Confirmed with `n_warm=3` paired ABBA (`1,046.46 -> 1,065.71 tok/s`, `+1.84%`, `10.871 -> 10.648 ms/rd`, `-2.05%`, exact SHA match) after an initial 2-iter run saw a single-iteration outlier.
3. **1x DGX Spark (`sm_121a`) live rerun status:** CPU-only `sm_121a` CUDA compilation, `5/5` CPU CTests, and `sm_120a -> sm_121a` static portability checks (`0/0 B` spills) passed; a live 1x DGX Spark benchmark rerun for `301ef7153` / `b95c6b305` remains pending. All live 1x DGX Spark numbers in this repository remain measured on `35e0a5594`.
