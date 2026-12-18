# Item 80 Phase 4 — Unified `sm_120` + `sm_121a` PRO 6000 Verification & Roofline Sprint (`NemoChonk-Nano-95B-A7B-Preview`)

**Authors / Equal Credit:** Lasse (`Maxrio9`) & Niklas Lenz (`Nipale-ai`)  
**Date:** 2026-12-18 (UTC)  
**Branch / Commits (Private Only — Not Pushed):** `private/nemochonk-nano-95b-unified` in `<engine-worktree>`  
- Base (Phase 3 PRO 6000): `86683b069`  
- Imported `DGX Spark` GB10 commits (`<worktree>`, read-only): `c93b0ab44`, `f0a6e9871`, `e4cffd88c`  
- Unified `sm_120` + `sm_121a` commit: **`0ec719ed9`** — `nemochonk: unify planar MXFP8 T=1 fused v8 GEMV, SM-aware Split-K, and CTA barrier sync`  
**Hardware (GPU 0 ONLY):** `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`sm_120`, 96 GiB GDDR7, 188 SMs, 96 MiB L2, 1,792 GB/s peak DRAM BW, Driver `580.196.07`, Power Limit `600.00 W / 600.00 W`, Max SM `3090 MHz`, Max Mem `14001 MHz`, CUDA `13.1`)  
**Tooling:** `cuda-xray v0.4.1` (`dev-check --arch sm_120a`, `arch-check --target-arch sm_121a`, `next`), `nsys --cuda-graph-trace=node` (`2025.4.1`)  
**Raw Artifacts:** `<scratch>/nemochonk_phase4_bench_initial.json`, `<scratch>/nemochonk_phase4_final_bench.json`, `<scratch>/nemochonk-p4-nsys/p4_{plain,mtp3}_c1.sqlite`, `<scratch>/nemochonk_ubench/bench_p4_planar_mxfp8.cu`

---

## 1. Executive Summary — Phase 3 (`86683b069`) vs Initial `e4cffd88c` vs Unified `0ec719ed9`

All measurements are **warm `8K` prompt (`8,192` tokens, `--no-prefix-cache --prompt-cache 0`, `400` generated tokens, `temperature=0`, median of 3 warm runs after 1 warmup)** via `bin/basalt --serve` on RTX PRO 6000 workstation GPU 0 (`600 W` power limit):

| Scenario | Phase 3 (`86683b069`) | Initial `e4cffd88c` | **Unified `0ec719ed9` (med/3)** | Gain vs Phase 3 |
|---|---:|---:|---:|---:|
| **PRO 6000 Plain `c=1`** (`--mtp-depth 0`) | `156.52 tok/s` (`6.39 ms/tok`) | `143.48 tok/s` (`6.97 ms/tok`) | **`163.57 tok/s`** (`6.11 ms/tok`, peak `163.76`) | **`+4.5%` (`-0.28 ms/tok`)** |
| **PRO 6000 8K Warm TTFT (Plain)** | `998.5 ms` (`8,204.3 pp/s`) | `827.1 ms` (`9,904.5 pp/s`) | **`829.0 ms`** (**`9,881.8 pp/s`**) | **`-17.0%` (`+20.4%` pp/s)** |
| **PRO 6000 8K Warm TTFT (MTP3)** | `1,014.4 ms` (`8,075.7 pp/s`) | `844.4 ms` (`9,701.6 pp/s`) | **`844.5 ms`** (**`9,700.4 pp/s`**) | **`-16.7%` (`+20.1%` pp/s)** |
| **PRO 6000 MTP3 `c=1` (`TOK_8K`)** | `230.80 tok/s` (`9.52 ms/rd`) | `223.70 tok/s` (`9.61 ms/rd`) | **`235.96 tok/s`** (`9.37 ms/rd`, peak `237.67`) | **`+2.2%` (`-0.15 ms/rd`)** |
| **PRO 6000 MTP3 `c=1` (C++ Code Prompt)** | `308.19 tok/s` (`10.36 ms/rd`, `3.20 tok/rd`, `988.2 ms` pf, 7,614 tok) | `255.98 tok/s` (`9.74 ms/rd`, `2.50 tok/rd`, 8,009 tok) | **`255.93 tok/s`** (**`9.68 ms/rd`**, `2.48 tok/rd`, **`851.2 ms` pf**, 8,020 tok) | **`-6.6% ms/rd` / `+22.3% pp/s`** (see §1 notes) |
| **PRO 6000 Plain `c=4` agg (wall / slot3)** | `408.70` / `407.81 tok/s` | `420.04` / `420.04 tok/s` | **`425.22`** / **`424.27 tok/s`** (warm `440.56`) | **`+4.0%` (`+16.5 tok/s`)** |
| **PRO 6000 MTP3 `c=4` agg (slot3 / wall incl. tail)** | `454.36` / `434.54 tok/s` (`17.26 ms/rd`) | `539.77` tok/s (`15.94 ms/rd`) | **`520.87`** (peak `534.72`) / **`488.86 tok/s`** (**`15.51 ms/rd`**, run2 `15.34 ms/rd`) | **`+14.6%` slot3 / `+12.5%` wall (`-10.1% ms/rd`)** |
| **Sim 32 GB Offload Plain `c=1`** (`--vram-reserve-mib 65536`) | `126.63 tok/s` (`8,731.3 ms` pf) | `122.04 tok/s` (`7,761.7 ms` pf) | **`129.56 tok/s`** (`7,823.8 ms` pf, `89.05%` VRAM hit) | **`+2.3%` dec / `+11.6%` pp/s** |
| **Sim 32 GB Offload MTP3 Adaptive `c=1`** | `144.94 tok/s` (`8,922.3 ms` pf) | `145.85 tok/s` (`7,839.7 ms` pf) | **`152.17 tok/s`** (`7,809.7 ms` pf, `86.52%` VRAM hit) | **`+5.0%` dec / `+14.2%` pp/s** |

> **Flagged Odd Numbers & Root Causes (per `AGENTS.md`):**
> 1. **`MTP3-c4` `slot3_agg` (`520.87` final vs `539.77` initial `e4cffd88c`):** Per-round GPU latency actually **improved further** from `15.94 ms/rd` (`e4cffd88c`) to **`15.51 ms/rd`** (`0ec719ed9`, `15.34 ms/rd` on run 2; vs `17.26 ms/rd` in Phase 3 = **`+11.3%` faster per round**). The lower headline tok/s on `0ec719ed9` was pure drafting acceptance variance (`195–207` rounds vs `185–186` rounds on `e4cffd88c`); at 186 rounds, `15.51 ms/rd` equals `555.0 tok/s`.
> 2. **`MTP3-CODE-c1` (`255.93 tok/s` vs Phase 3 `308.19 tok/s`):** Phase 3's exact 7,614-token prompt text was not saved on disk, so Phase 4 used a reproducible 8,020-token slice of `src/models/nemochonk/forward.cpp` (`2.48 tok/rd`, `63.7%` acc vs Phase 3's `3.20 tok/rd`, `82.1%` acc). Comparing hardware-only latency, Phase 4 is **`9.68 ms/rd` vs `10.36 ms/rd` (`-6.6%` faster per round)** and **`851.2 ms` for 8,020 tok (`9,422 pp/s`) vs `988.2 ms` for 7,614 tok (`7,705 pp/s`, `+22.3%` faster prefill)**.
> 3. **Greedy SHA variation on 400-token runs:** Same root cause as Phase 3 — non-deterministic FP32 `atomicAdd` accumulation order across 10 routed experts in `y_lat_accum_` can flip a close argmax tie past token ~150; Tier B single-step 262,144-way full-vocab KL is `1.673e-07` resident / `5.711e-08` offload-32g.

---

## 2. Root-Cause Forensics & Unified Fix (`0ec719ed9`)

Comparing `nsys` traces of `e4cffd88c` vs Phase 3 `86683b069` on RTX PRO 6000 immediately isolated both the massive gains and the single regression:

### What Won Automatically on `sm_120a` from `e4cffd88c`
- **T=1 MoE W2 (`mxfp4_nongated_w2_indexed_kernel` `v8.u32 L2::evict_first`):** `27.9 us -> 13.8 us` (**`2.02x` faster**, `-0.395 ms/tok`).
- **T=1 MoE W1 (`mxfp4_nongated_w1_indexed_kernel` `v8.u32 L2::evict_first`):** `16.4 us -> 15.5 us` (`+5.8%`).
- **Native Blackwell `e2m1 × e4m3` grouped MoE (`mxfp4_native_w1_m16_fused_fp8` + `w2_m16`):** W1 `37.7 -> 25.5 us` (**`1.48x`**), W2 `43.9 -> 32.8 us` (**`1.34x`**), cutting `MTP3-c4` from `17.26 -> 15.94 ms/rd`.
- **Planar MXFP8 prefill dequant (`mxfp8_planar_dequant_v8ef`):** `109.1 -> 79.3 us` (`1.38x`), `14.0 -> 9.5 us` (`1.47x`), `64.8 -> 44.4 us` (`1.46x`).
- **Prefill TC Flash-DSA (`dsa_sparse_mqa_tc_fp8`), FP8 TC Indexer (`dsa_indexer_score_tc`), 2-row-ILP GDP (`gdp_rank3_warp_step_hm_ilp`), and pipelined `m32` MoE:** Cut 8K Warm TTFT from `998.5 -> 829.0 ms` (`+20.4%` pp/s).

### Why `e4cffd88c` Regressed `PLAIN-c1` (`156.52 -> 143.48 tok/s`) and `MTP3-c1` (`230.80 -> 223.70 tok/s`) on PRO 6000
1. **136 extra `mxfp8_quant_act_u32_kernel` launches at `T=1`:** Unifying `T=1` into `mxfp8_planar_mma` added `~0.55 ms/tok` of CUDA Graph launch/dependency overhead on PRO 6000.
2. **SM starvation on 188-SM PRO 6000 (`row_blocks >= 96` hardcoded for 48-SM GB10):** `N=3072` (`row_blocks=192`, 40 calls) and `N=4096` (`row_blocks=256`, 36 calls) ran with `k_splits=1` (`1.0–1.36` single-warp CTAs/SM), dropping `N=3072` from `13.2–14.1 us` to `17.8 us`.
3. **Lachesis `cta-barsync` failure in `mxfp8_planar_mma_w1_stage`:** `cuda-xray dev-check` caught `__syncwarp()` around shared-memory staging `sw` (fixed to `__syncthreads()`).

### Standalone Cold-L2 Microbenchmark Proof (`<scratch>/nemochonk_ubench/bench_p4_planar_mxfp8.cu`)
Rotating 4×227 MB weight slabs (910 MB >> 96 MiB L2) on PRO 6000 GPU 0 (`sm_120a`):

| Shape (`N × K`) | `e4cffd88c` `T1_mma` | **NEW `T1_fW4` (`planar_fused_t1_v8`)** | `T4_c8` (`k_splits=1`) | **NEW `T4_c4` (`s1` / `s4`)** | Achieved BW (T1 / T4) |
|---|---:|---:|---:|---:|---:|
| `gdp_in` (`18528 × 3072`) | `43.6 us` | **`40.0 us`** (`+9.0%`) | `45.0 us` | **`41.2 us`** (`c4 s1`) | **`1,467 / 1,425 GB/s`** |
| `dense_w1` (`12288 × 3072`) | `29.0 us` | **`28.5 us`** (`+1.8%`) | `29.5 us` | **`29.0 us`** (`c4 s1`) | **`1,368 / 1,343 GB/s`** |
| `dense_w2` (`3072 × 12288`) | `49.1 us` | **`31.4 us`** (**`1.56x`**) | `51.2 us` | **`32.7 us`** (`c4 s4`, **`1.57x`**) | **`1,240 / 1,187 GB/s`** |
| `gdp_out` / `attn_o` (`3072 × 4096`) | `18.8 us` | **`12.3 us`** (**`1.53x`**) | `22.6 us` | **`16.4 us`** (`c4 s4`, **`1.38x`**) | **`1,057 / 793 GB/s`** |
| `dsa_q` (`4096 × 3072`) | `17.5 us` | **`12.3 us`** (**`1.42x`**) | `18.1 us` | **`16.4 us`** (`c4 s4`, **`1.10x`**) | **`1,058 / 791 GB/s`** |
| `small_512` (`512 × 3072`) | `10.3 us` | **`6.1 us`** (**`1.69x`**) | `15.7 us` | **`12.0 us`** (`c4 s4`) | `267 / 159 GB/s` |
| `small_256` (`256 × 3072`) | `10.3 us` | **`4.6 us`** (**`2.24x`**) | `14.3 us` | **`12.2 us`** (`c4 s4`) | `175 / 79 GB/s` |

### Unified Design (Zero `#if __CUDA_ARCH__` Divergence)
- **Single-launch `mxfp8_planar_fused_t1_v8_w4_kernel` (`mxfp8_linear.cu`):** Operates on the **exact same 32B-aligned planar MXFP8 layout** (`codes[N,K]` + `scales[N,K/32]`), using `ld.global.L1::no_allocate.L2::evict_first.v8.u32` where each lane owns one 32-element sub-block (`34 regs`, `0 spills`, `100%` occ, `0.00e+00` bit-exact vs MMA). Wins on **both** `sm_120a` and `sm_121a`.
- **Runtime `sm_count`-aware Split-K (`mxfp8_mma.cu`):** Queries `cudaDevAttrMultiProcessorCount` once per device. On high-SM GPUs (`sm_count >= 96`, e.g., PRO 6000 `188 SMs` / RTX 5090 `170 SMs`), dispatches `c4_sk` (`k_splits=4`) for `row_blocks < 2 * sm_count` and `c4` no-splitk (`8.7 KB` SMEM) for `row_blocks >= 2 * sm_count`. On 48-SM GB10 (`sm_count < 96`), preserves `e4cffd88c`'s proven `c8`/`c4_sk` schedule while inheriting the `__syncthreads()` Lachesis fix and `#pragma unroll 1` hygiene.

---

## 3. `cuda-xray v0.4.1` Gate Table (`sm_120a` + `sm_121a`) & Build Hygiene

All 7 modified/new `.cu` files passed CPU-only `cuda-xray v0.4.1 dev-check --arch sm_120a` (**0 spills**, `VERIFIED_LITMUS_CLEAN`, `GO_TO_GPU`; `--allow-blackwell-shims` used for `v8.u32 L2::evict_first` PTX parsing in `evtchk`) and `arch-check --target-chip gb10 --target-arch sm_121a` (`"ok": true, "portable": true, "errors": []`):

| File | Key Kernel(s) | `sm_120a` Regs / SMEM / Occ | Spills | Lachesis Sync | `sm_121a` `arch-check` |
|---|---|---:|---:|---|---|
| `mxfp8_linear.cu` | `mxfp8_planar_fused_t1_v8_w4_kernel`, `planar_dequant_v8ef` | `34 / 22` / `0 B` / **`100.0%`** | `0/0 B` | `VERIFIED_LITMUS_CLEAN` (`cta-barsync`) | **PASS** (`portable: true`) |
| `mxfp8_mma.cu` | `mxfp8_planar_mma_n8/n16_{c8,c4,c4_sk}` | `95–164` / `8.7–16.9 KB` / `17–33%` | `0/0 B` | `VERIFIED_LITMUS_CLEAN` (`cta-barsync`) | **PASS** (`portable: true`) |
| `mxfp4_mma.cu` | `mxfp4_native_w1/w2_{m16,m32_pipe}` | `51–114` / `17.6–42.9 KB` / `33–67%` | `0/0 B` | `VERIFIED_LITMUS_CLEAN` (`atomic-global-reduce`, `cta-barsync`) | **PASS** (`portable: true`) |
| `latent_moe.cu` | `mxfp4_nongated_w1/w2_indexed`, `grouped_mma` | `40–72` / `8.8–13.3 KB` / `50–100%` | `0/0 B` | `VERIFIED_LITMUS_CLEAN` (`cta-barsync`) | **PASS** (`portable: true`) |
| `nemochonk_ops.cu` | `bf16_gemv_{bf16,f32}_t{1,4}_w4`, `dsa_bf16_splitk` | `22–40` / `0–16.5 KB` / `83–100%` | `0/0 B` | `VERIFIED_LITMUS_CLEAN` (`cta-barsync`) | **PASS** (`portable: true`) |
| `dsa_sparse_mqa.cu` | `dsa_sparse_mqa_tc_fp8`, `dsa_indexer_score_tc` | `110 / 48` / `25.0 / 12.9 KB` / `33–83%` | `0/0 B` | `VERIFIED_LITMUS_CLEAN` (`cta-barsync`) | **PASS** (`portable: true`) |
| `gdp_rank3.cu` | `gdp_rank3_warp_step_hm_ilp`, `conv1d_l2norm_fused` | `58–62` / `20.6 / 2.0 KB` / `66.7%` | `0/0 B` | `VERIFIED_LITMUS_CLEAN` (`cta-barsync`) | **PASS** (`portable: true`) |

- **`nvcc --time` (`sm_120a`):** `mxfp4_mma.cu` `1.57 s`, `mxfp8_linear.cu` `2.28 s`, `mxfp8_mma.cu` `3.78 s` (all far under the 1–2 min TU budget).
- **Repo Hygiene Scripts:** `check_cu_includes.sh` **PASS**, `check_stderr_logging.sh` **PASS**, `check_platform_boundary.sh` **PASS**, `check_model_layering.sh` **PASS**.

---

## 4. Parity & Unit Test Verification

1. **CPU CTest (`nemochonk_pack_test`, `nemochonk_cpu_offload_oracle_test`, `spec_tests`, `kernels_header_tests`):** **4/4 PASSED (`1.92 s`)**.
2. **Tier A GPU Kernel Parity (`nemochonk_gpu_parity_test` on PRO 6000 `sm_120`):** **ALL 5/5 ORACLES PASSED**:
   - `[wide_residual]` `streams rel=0.00e+00 max=0.00e+00 | n1 rel=0.00e+00 | n2 rel=0.00e+00 | scale_diff=0/384 fp8_diff=0/12288`
   - `[gdp_rank3]` `prefill out rel=6.65e-05 conv rel=0.00e+00 ssm rel=1.29e-07 | dec4 out rel=1.12e-04 s0=1.27e-07 rb_s1=1.34e-07 s3=1.32e-07`
   - `[dsa_sparse_mqa]` `k132_diff=0/8448 kv528_diff=0/33792 | scores rel=4.38e-08 topk_sum_diff=6.71e-08 | attn rel=1.59e-05 max=9.77e-04 cos=1.000000`
   - `[latent_moe]` `router id_diff=0/40 w_rel=9.15e-08 | mxfp4_t1 rel=3.34e-03 cos=0.999995 | grouped_mma rel=4.01e-02 cos=0.999199 m16_vs_m32=2.25e-07`
   - `[mxfp8_linear]` `ex_diff=0/384 qx_diff=0/12288 | gemv rel=0.00e+00 | planar_t1 rel=0.00e+00 max=0.00e+00 | planar_mma rel=0.00e+00 max=0.00e+00 | planar_dq+cublas rel=2.79e-02`
3. **Tier B Resident E2E Parity (`nemochonk_e2e_parity_test --ref-logits <scratch>/nemochonk_resident_logits.bin`):** **PASSED** — `top1=34` (exact), `top64 KL=1.661e-07`, **full-vocab 262,144-way `KL=1.673e-07`** (598× below `1e-4`), MTP 3/3 exact `[1073, 2731, 14852]`, verify+rollback `4/4` accepted.
4. **Tier B Simulated 32 GB Offload E2E Parity (`nemochonk_e2e_parity_test --offload-32g --ref-logits <scratch>/nemochonk_resident_logits.bin`):** **PASSED** — `top1=34` (exact), `top64 KL=1.657e-07`, **full-vocab 262,144-way `KL=5.711e-08`** (1,750× below `1e-4`), MTP 3/3 exact `[1073, 2731, 14852]`, verify+rollback `4/4` accepted (`47.9%` cold VRAM hits, `0` dropped).

---

## 5. Clean GPU 0 Release Proof

Verified before yield:
- `nvidia-smi -i 0`: `0, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 2 MiB, 97887 MiB, 0 %, 16.05 W, 40 C`
- `nvidia-smi -i 0 --query-compute-apps`: **0 compute apps**
- Zero remote pushes, zero contact with other test site / `DGX Spark` / `second DGX Spark` / `desktop test machine`, `<worktree>` untouched. GPU 0 is 100% free for TensorFold FITQ Round 3B.
