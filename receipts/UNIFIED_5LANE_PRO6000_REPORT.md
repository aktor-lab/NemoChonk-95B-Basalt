# Unified 5-Lane NemoChonk-Nano-95B Verification Report (`301ef7153`)

- **Equal Collaborators:** Lasse (`@lasse_ai`) & Niklas Lenz (`@niklaslenz_ai`)
- **Date:** 2026-12-20
- **Engine Repository / Branch:** `https://github.com/aktor-lab/basalt` (`nemochonk-nano-95b`)
- **Published Commit:** `301ef71534202f3920c29d98b69d40d669877648` (`301ef7153`)
- **Prior Public Baseline:** `35e0a5594067cf0fe734131dc25f47d5bbc2686c` (`35e0a5594`)
- **Overlay Compatibility:** 100% compatible with published `t4h6` (`nemochonk_trunk_4.0bpw_head_6.0bpw.ncto`) and `t4h4` (`nemochonk_trunk_4.0bpw_head_4.0bpw.ncto`) overlays as well as lossless MXFP8 execution.

---

## 1. Unified Optimization Lanes

1. **EXL3 Linear GEMM & Prefill Dequantizer:** 8-warp 1-band/warp GEMM layout, single-kernel DRAM-overlapped fused input FWHT128 + `suh` prep (`K2=8`, `T=1..32`), divisor-balanced deterministic ticketed Split-K with cacheline-padded tickets, and FP16x2 SIMD `K2=8` BF16 prefill dequantizer.
2. **Blackwell PDL MXFP4 MoE Pipeline:** Programmatic Dependent Launch overlap across `W1`, `W2`, and reduction; unified 17.4 KiB 2-half `K=2048` `W2` stage across `T<=8` and `T=9..16` (`0.00e+00` batch-width invariance); PDL-chained deterministic pair reduction + Latent RMSNorm (`mxfp4_reduce_pairs_rmsnorm_det_kernel`).
3. **Warp-Pair FWHT128 & `K2=12` Prefetch:** zero-barrier single-warp paired FWHT128 epilogue, fused `T=2..16` EXL3 `K2=8` double-buffered activation staging with PDL overlap, and software-pipelined 4-warp `K2=12` LM head prefetch.
4. **Wide-GPU MTP-3 & Sampling:** wide-GPU `131,072` draft screening vocabulary cap (target verification remains exact over all `262,144` tokens), tuned wide-GPU MTP-3 confidence gates (preserving compact-GPU thresholds), `T<=8` batched verify depth cap (`B>=2`) with uniform-width CUDA Graph padding, and 32-way split-vocab `float4` deterministic argmax (`16.40 -> 6.14 us`, `2.67x`, up to `2,045 GB/s`).
5. **Non-Weight Decode Fusions & Graphed MTP KV Advance:** single-launch GDP rank-3 decode megakernel (solo and batch with direct `db_buf`), fused 528B DSA KV + indexer prep with strided QKV, 1-pass `float4` 11-bit radix TopK, compact-GPU `s48` MQA split, 384-thread `D=3072` norm kernels, 1-pass `float4` online-softmax argmax, and CUDA-graphed `advance_mtp_kv_target`.

---

## 2. RTX PRO 6000 Blackwell Paired Palindromic 8K ABBA Benchmarks (600 W)

Hardware: `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`sm_120a`, 600.00 W power limit, 3090 MHz / 14001 MHz, 100% VRAM resident with `512/512` experts/layer and `0` offloaded).
Protocol: 4-slot palindromic ABBA (`A1-B1-B2-A2`), 8K context, 400 generated tokens, `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`, `temperature=0`.

| Workload | Overlay | Metric | Prior (`35e0a5594`) | Unified (`301ef7153`) | Delta | Slot Spread (`A1/A2` vs `B1/B2`) |
|---|---|---|---:|---:|---:|---|
| `PLAIN c=1` | `t4h6` | Decode tok/s (`ms/rd`) | `226.20` (`4.421`) | **`265.49` (`3.767`)** | **`+17.37%`** (`-654 us/tok`) | `226.42/225.99` vs `265.57/265.41` |
| `PLAIN c=1` | `t4h4` | Decode tok/s (`ms/rd`) | `231.72` (`4.315`) | **`275.40` (`3.631`)** | **`+18.85%`** (`-684 us/tok`) | `231.78/231.67` vs `275.48/275.33` |
| `MTP-3 c=1` (prose) | `t4h6` | Decode tok/s (`ms/rd`) | `295.52` (`7.221`) | **`347.65` (`6.077`)** | **`+17.64%`** (`+18.83%` pass/s) | `298.84/292.21` vs `346.26/349.04` (`tau=2.122->2.099`) |
| `MTP-3 c=1` (prose) | `t4h4` | Decode tok/s (`ms/rd`) | `308.39` (`7.220`) | **`363.22` (`5.913`)** | **`+17.78%`** (`+22.10%` pass/s) | `304.95/311.84` vs `360.98/365.46` (`tau=2.235->2.151`) |
| `MTP-3 c=1` (code, `--suffix-draft 0`) | `t4h6` | Decode tok/s (`ms/rd`) | `295.02` (`7.066`) | **`377.94` (`5.927`)** | **`+28.11%`** (`+19.24%` pass/s) | `299.45/290.59` vs `367.63/388.26` (`tau=2.085->2.241`) |
| `MTP-3 c=1` (JSON, `--suffix-draft 0`) | `t4h6` | Decode tok/s (`ms/rd`) | `361.94` (`7.915`) | **`441.94` (`6.690`)** | **`+22.10%`** (`+18.32%` pass/s) | `357.73/366.15` vs `437.54/446.34` (`tau=2.865->2.955`) |
| `c=4 PLAIN` | `t4h6` | Pure (`slot3`) / Wall (`slot0`) | `548.05` / `387.11` | **`672.79` / `447.69`** | **`+22.76%`** / **`+15.65%`** | `s3: 548.34/547.75` vs `672.60/672.97` |
| `c=4 MTP-3` (prose) | `t4h6` | Pure (`slot3`) / Wall (`slot0`) | `581.95` / `387.46` | **`761.19` / `466.34`** | **`+30.80%`** / **`+20.36%`** | `s3: 585.61/578.29` vs `751.56/770.82` (3-slot floor `751.70`, `+29.17%`) |
| `c=4 MTP-3` (mixed) | `t4h6` | Pure (`slot3`) / Wall (`slot0`) | `536.40` / `329.44` | **`738.92` / `400.48`** | **`+37.75%`** / **`+21.56%`** | `s3: 536.56/536.25` vs `739.56/738.28` |
| `128K` Needle (`8492-ALPHA-9173`) | `t4h6` | Exact Retrieval | - | **PASS** (`5,562.2 ms` pf, `16,061.5 pp/s`, `262.30 tok/s` dec) | PASS | Exact prefix hit |
| `128K` Needle (`8492-ALPHA-9173`) | `t4h4` | Exact Retrieval | - | **PASS** (`5,569.8 ms` pf, `16,039.5 pp/s`, `341.15 tok/s` dec) | PASS | Exact prefix hit |

8K prefill latency also improved across every measured workload (`403.4 -> 396.5 ms` `t4h6` PLAIN, `405.4 -> 398.9 ms` `t4h4` PLAIN, `417.1 -> 407.6 ms` `t4h6` MTP-3, `395.1 -> 385.2 ms` code, `515.2 -> 501.4 ms` JSON).

---

## 3. Quality, Parity, and Portability Verification

- **E2E Parity (`nemochonk_e2e_parity_test` on RTX PRO 6000):**
  - Base lossless vs resident BF16 reference: **PASS** (`top1 = 34`, `logit[34] = 29.6857` vs ref `29.7692`, `top64 KL = 1.305e-07`, `262,144`-way **`KL = 1.567e-07`**, `MTP = [1073, 2731, 14852]`, `100%` VRAM expert hits).
  - `t4h6` overlay vs prior unified lane: **PASS** (`top1 = 34`, `logit[34] = 29.0195`, `top64 KL = 3.293e-07`, `262,144`-way **`KL = 3.492e-09`**, `MTP = [1073, 2731, 14852]`, `verify+rollback = 4/4`, `100%` VRAM expert hits).
- **GPU Kernel Parity (`nemochonk_gpu_parity_test` on RTX PRO 6000):**
  - All `5/5` Tier A oracles + R2/R3/R4 + `9/9` EXL3 shapes (`decode_inv = 0.00e+00`) + MoE batch-width invariance (`T=2,4,8,12,16,20 det_inv = 0.00e+00`) + split-32 `float4` argmax (`16.40 -> 6.14 us`, `2.67x`, `2,045 GB/s`, 0 mismatches) + GDP megakernel (`ring_diff = 0.00e+00`, `batch0_diff = 0.00e+00`) + fused MoE `reduce_rmsnorm_det` (`t1 = 0.00e+00`, `t4 = 0.00e+00`) + fused DSA prep & 8K TopK (`kv=0, ik=0, qf=0, we=0, s48_rel=0.00e+00, topk8k_mism=0`) + 384-thread norms & 1-pass online softmax (`arg_mism=0, prob_diff=1.19e-07`) **PASSED**.
- **Static Portability (`cuda-xray check --arch sm_120a --target-arch sm_121a`):**
  - `25/25` modified kernel entries across all 6 `.cu` files: `0/0 B` local spills, `VERIFIED_LITMUS_CLEAN` or `SKIPPED_PURE_ALU`, and `PORTABLE` (`sm_120a -> sm_121a`).
- **CPU-Only Build & Test Verification:**
  - `4/4` repo hygiene scripts PASS (`check_cu_includes.sh`, `check_model_layering.sh`, `check_platform_boundary.sh`, `check_stderr_logging.sh`).
  - `5/5` CPU CTests PASS (`nemochonk_pack_test`, `nemochonk_tp2_math_test`, `nemochonk_cpu_offload_oracle_test`, `nemochonk_overlay_test`, `exl3_cpu_parity`).
  - CPU-only CUDA compilation verified for BOTH `sm_120a` (`120a-real`) and `sm_121a` (`121a-real`).

---

## 4. Honest Disclosures

1. **Deterministic FP32 Reduction-Tree Shift on Greedy 400-Token SHA:**
   - `PLAIN c=1` on `301ef7153` is 100% deterministic across all 12/12 warm runs (`479eed7224a3` on `t4h6`, `e1e0c9a67f3a` on `t4h4`), while differing from the prior `35e0a5594` greedy trajectory because the vectorized 384-thread `D=3072` norms and GDP decode megakernel use a different FP32 reduction tree (`~1e-7` ULP). Full-vocab `262,144`-way KL vs the prior lane is `3.492e-09` (`1.567e-07` vs BF16 reference).
2. **`c=4 MTP-3` Prose Slot Spread:**
   - Across four unified `c=4 MTP-3` prose slots, three slots landed within `0.03%` (`751.56`, `751.78`, `751.63 tok/s`) while one slot reached `770.82 tok/s` due to online MTP-3 acceptance variance. Even at the conservative 3-slot floor of `751.70 tok/s` pure (`462.98` wall), the gain over `35e0a5594` is `+29.17%` pure (`+19.49%` wall).
3. **1x DGX Spark (`sm_121a`) Live Rerun Status:**
   - CPU-only `sm_121a` compilation and `25/25` `cuda-xray` `sm_120a -> sm_121a` static portability checks (`0/0 B` spills) passed. Live 1x DGX Spark unified benchmark execution is pending update; all live Spark numbers in this repository remain accurately labeled as measured on `35e0a5594`.
