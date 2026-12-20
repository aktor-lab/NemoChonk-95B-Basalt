# Calibrated EXL3 4-bit Trunk and 6-bit/4-bit Head Overlay for NemoChonk-Nano-95B (RTX PRO 6000 Receipt)

Date: 2026-12-20 (UTC)
Authors: Lasse (@lasse_ai), Co-authored-by: Niklas Lenz (@niklaslenz_ai)
Repository: https://github.com/aktor-lab/basalt (branch `nemochonk-nano-95b`)
Base commit: `30cfd50d8`
Engine commit: `35e0a5594067cf0fe734131dc25f47d5bbc2686c`
Hardware: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120a`, 96 GiB GDDR7, 188 SMs, 1,792 GB/s peak, power limit 600.00 W / 600.00 W, max SM 3090 MHz, max Mem 14001 MHz, CUDA 13.1)

## 1. Architecture and Backward Compatibility

Added opt-in `--trunk-overlay <path>` loading calibrated EXL3 (`.ncto v1`) matrices on top of `NemoChonk-Nano-95B-A7B-Preview.basalt` with zero changes to lossless MXFP8 mode when omitted.

- Format and loader (`src/models/nemochonk/overlay.hpp`, `src/models/nemochonk/overlay.cpp`): 64-byte aligned `.ncto v1` container storing standard output-major ExLlamaV3 `mul1` trellises (`type = 160 + k2`), FP16 `suh`/`svh` Hadamard scale vectors, and JSON calibration provenance via `basalt::platform` file APIs.
- High-BW Blackwell dense EXL3 kernels (`src/models/nemochonk/kernels/exl3_linear.hpp`, `src/models/nemochonk/kernels/exl3_linear.cu`):
  - `K2=8` (4.0 bpw) load-time intra-band repack into lane-interleaved layout for single 256-bit `ld.global.L1::no_allocate.L2::evict_first.v8.u32` + warp-shuffle state decode (`56 regs`, `0/0 B spills`, `100%` occ at `T <= 4`).
  - `K2=12` (6.0 bpw) coalesced `v8.u32` + `v4.u32` into shared memory (`72 regs`, `0/0 B spills`, exact `1.0x` global traffic).
  - Fused output epilogue (`FWHT_128` + `* svh` + optional Clamped-ReLU^2 + configurable `ld_y`) with PDL-overlapped input `FWHT_128` prep and SM-count-aware deterministic ticketed Split-K (`0.00e+00` batch-width invariance across `T = 1, 4, 8, 16, 20`).
  - Prefill (`T > 32`): vectorized `exl3_dequant_bf16_kernel` into existing `mx8_w_bf16_tmp_` followed by cuBLAS BF16 Tensor Core GEMM.
- Sensitive small tensors preserved lossless: `gdp_decay`/`gdp_beta` (`32 x 96 x 3072` = 9.7 MB planar MXFP8), DSA indexer `idx_wq_b` (`8 x 512 x 3072` = 13.0 MB planar MXFP8) and `idx_wk`, and MoE routers `ffn_gate_inp` (BF16).
- Quantizer (`tools/convert/nemochonk_trunk_overlay.py`): quantizes all 200 trunk + 7 `mtp_layers.0` 128-aligned projections at 4.0 bpw EXL3 plus optional `output.weight` at 6.0 bpw or 4.0 bpw EXL3 using ExLlamaV3 v1.7.4 `quantize_exl3` (`mul1` codebook, `sigma_reg = 0.025`, `apply_out_scales = None`) and real FP32 Hessians `H = X^T X`.

## 2. Calibration Hygiene

- Calibration corpus: 256 rows x 2,048 tokens = 524,288 tokens tokenized with NemoChonk Tekken v15 from ExLlamaV3 `standard_cal_data` (`wiki.utf8` 147,456 tok, `code.utf8` 131,072 tok, `c4.utf8` 114,688 tok, `technical.utf8` 49,152 tok, `multilingual.utf8` 40,960 tok, `tiny.utf8` 40,960 tok; zero source cycling).
- Disjointness verification: 0 overlapping 16-token n-grams against all 8 held-out multi-domain KL eval prompts (`eval_16gram_overlap = 0`) and 0 overlapping 16-token n-grams against the 8K benchmark prompt (`bench8k_16gram_overlap = 0`).
- Exact FP32 Hessians: 217 unique `H = X^T X` matrices captured directly from Basalt lossless `30cfd50d8` MXFP8 activations across all 40 trunk blocks, `h_final_`, and teacher-forced `mtp_layers.0` (427.1 s on RTX PRO 6000).
- Quantization proxy error across all 207 calibrated 4.0 bpw trunk + MTP matrices: mean `0.001672`, zero NaN/Inf `suh`/`svh`, `exl3.py` reference spot-check on `blk.0.gdp_qkvz.weight` confirmed `proxy_err = 0.000335`.

## 3. Verification Gates (`cuda-xray`, Parity, Unit Tests, Hygiene)

- `cuda-xray check src/models/nemochonk/kernels/exl3_linear.cu --arch sm_120a --target-arch sm_121a`: `GO_TO_GPU`, `0 B` stack/lmem, `0/0 B` spills across all 17 kernel entries, `Sync Pre-Gate: VERIFIED_LITMUS_CLEAN (templates=['cta-barsync'])`, `Arch-Check (sm_121a): PASS (verdict=PORTABLE)`.
- `nvcc --time` on `exl3_linear.cu`: under 7 s total TU compile time.
- CPU CTest (`nemochonk_pack_test`, `nemochonk_tp2_math_test`, `nemochonk_cpu_offload_oracle_test`, `nemochonk_overlay_test`, `spec_tests`, `kernels_header_tests`, `exl3_cpu_parity`): 7/7 PASSED.
- Repo hygiene scripts (`check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh`, `check_model_layering.sh`): 4/4 PASSED.
- GPU kernel parity (`nemochonk_gpu_parity_test`): ALL 5/5 Tier A oracles + R2/R3/R4 + all 6 EXL3 dense linear cases (`K2=8` BF16/strided/Clamped-ReLU^2/FP32 and `K2=12` BF16/FP32) PASSED with `0.00e+00` batch-width invariance across `T = 1, 4, 8, 16, 20` and `1.66e-03` BF16 dequant relative L2 vs FP64 CPU reference.
- Lossless baseline backward compatibility (`nemochonk_e2e_parity_test`, `--trunk-overlay` omitted): PASSED (`top1 = 34` exact, `top64 KL = 1.305e-07`, 262,144-way full-vocab `KL = 1.567e-07`, MTP 3/3 exact `[1073, 2731, 14852]`, verify+rollback `4/4`).

## 4. Full-Vocab 262,144-Way KL and MTP3 `tau` Pareto Frontier

Measured across 8 held-out multi-domain prompts (`systems_cuda`, `math_proof`, `python_algo`, `physics_prose`, `json_structured`, `multilingual`, `financial_analysis`, `long_extraction`), 32 teacher-forced continuation steps per prompt (256 full-vocab 262,144-way distributions) vs lossless `30cfd50d8` MXFP8 reference, plus 128-token greedy MTP3 rollouts per domain:

- Baseline lossless MXFP8 (`5.44 GB/tok` active): mean KL `0.000000`, top-1 `100.00%`, top-5 inclusion `100.00%`, MTP3 `tau = 2.440 tok/rd` (`54.2%` draft acc, 418 rounds).
- 4.0 bpw EXL3 trunk + MXFP8 `lm_head` (`3.59 GB/tok` active, `-34.0%`, overlay `1.70 GB` on disk): mean KL `0.008755`, median KL `0.000580`, p95 KL `0.038421`, max KL `0.120477`, top-1 `98.05%` (`251/256`), top-5 inclusion `100.00%` (both directions), MTP3 `tau = 2.511 tok/rd` (`57.0%` draft acc, 409 rounds). Per-domain mean KL ranged from `0.003215` (`physics_prose`) to `0.013513` (`systems_cuda`).
- 4.0 bpw EXL3 trunk + 6.0 bpw EXL3 `lm_head` (`3.36 GB/tok` active, `-38.2%`, overlay `2.30 GB` on disk): mean KL `0.009925` (`+0.00117` nats over MXFP8 head), median KL `0.000600`, p95 KL `0.045146`, max KL `0.265981`, top-1 `98.05%` (`251/256`), top-5 inclusion `100.00%` (both directions), MTP3 `tau = 2.344 tok/rd` (`50.3%` draft acc, 439 rounds). Per-domain mean KL ranged from `0.003440` (`physics_prose`) to `0.016914` (`json_structured`).
- 4.0 bpw EXL3 trunk + 4.0 bpw EXL3 `lm_head` (`3.16 GB/tok` active, `-41.9%`, overlay `2.10 GB` on disk): mean KL `0.012442`, median KL `0.000964`, p95 KL `0.061256`, max KL `0.238930`, top-1 `95.70%` (`245/256`), top-5 inclusion `100.00%` (both directions), MTP3 `tau = 2.484 tok/rd` (`55.8%` draft acc, 415 rounds). Per-domain mean KL ranged from `0.004410` (`physics_prose`) to `0.020373` (`multilingual`).

## 5. Cold-L2 Microbench, Paired 8K Benchmarks, 128K Needle, and `nsys` Byte Accounting

All GPU benchmarks ran on RTX PRO 6000 at `600.00 W / 600.00 W` power limit, `--no-prefix-cache --prompt-cache 0`, 100% VRAM resident experts, 8,192-token prompt, 400 generated tokens (1 warmup + 3 warm runs per slot in ABBA order).

Cold-L2 standalone microbench (rotating >=300 MB slabs > 96 MiB L2):
- `lm_head` 6.0 bpw (`262144 x 3072`): `T=1` `378.2 us` (`1,598.5 GB/s`, `89.2%` peak, `1.34x` vs MXFP8 `507.5 us`), `T=4` `387.5 us` (`1.53x` vs `593.2 us`), `T=16` `407.5 us` (`1.33x` vs `540.4 us`).
- `lm_head` 4.0 bpw (`262144 x 3072`): `T=1` `269.4 us` (`1,496.8 GB/s`, `1.88x`), `T=4` `279.3 us` (`2.12x`), `T=16` `283.8 us` (`1.90x`).
- `gdp_qkvz` 4.0 bpw (`18432 x 3072`, 32 layers): `T=1` `23.0 us` (`1,234.5 GB/s`, `1.72x` vs MXFP8 `39.4 us`), `T=4` `26.4 us` (`1.63x` vs `43.0 us`), `T=16` `34.5 us` (`1.19x`).
- `dense_w1` / `dense_w2` 4.0 bpw (`12288 x 3072`): `T=1` `18.6 us` (`1.48x`) / `19.5 us` (`1.44x`).
- `shexp_w1` / `shexp_w2` 4.0 bpw (`4096 x 3072`): `T=1` `10.3 us` (`1.11x`) / `10.3 us` (`0.98x`), `T=4` `12.2 us` (`1.16x` / `1.15x`).

Paired ABBA 8K `plain c=1` (`--mtp-depth 0`):
- Baseline MXFP8 (`5.44 GB/tok`): A1 `201.60 tok/s` (`4.960 ms/rd`), A2 `201.26 tok/s` (`4.969 ms/rd`), mean `201.43 tok/s` (`4.965 ms/rd`, `201.4 pass/s`), 8K prefill `344.3 ms` (`23,794 pp/s`).
- Trunk 4.0 bpw + MXFP8 head (`3.59 GB/tok`): B1 `219.55 tok/s` (`4.555 ms/rd`), B2 `219.44 tok/s` (`4.557 ms/rd`), mean `219.50 tok/s` (`4.556 ms/rd`, `219.5 pass/s`, `+9.0%`), 8K prefill `405.9 ms` (`20,182 pp/s`).
- Trunk 4.0 bpw + 6.0 bpw EXL3 head (`3.36 GB/tok`): C1 `225.68 tok/s` (`4.431 ms/rd`), C2 `225.62 tok/s` (`4.432 ms/rd`), mean `225.65 tok/s` (`4.432 ms/rd`, `225.7 pass/s`, `+12.0%`), 8K prefill `406.2 ms` (`20,170 pp/s`).
- Trunk 4.0 bpw + 4.0 bpw EXL3 head (`3.16 GB/tok`): D1 `231.52 tok/s` (`4.319 ms/rd`, `231.5 pass/s`, `+14.9%`), 8K prefill `406.2 ms` (`20,167 pp/s`).

Paired ABBA 8K `mtp3 c=1` (`--mtp-depth 3 --no-mtp-adaptive`):
- Baseline MXFP8: A1 `265.15 tok/s` (`8.110 ms/rd`, `tau=2.174`), A2 `272.44 tok/s` (`8.248 ms/rd`, `tau=2.222`), mean `268.80 tok/s` (`8.179 ms/rd`, `122.3 pass/s`).
- Trunk 4.0 bpw + MXFP8 head: B1 `290.51 tok/s` (`7.421 ms/rd`, `tau=2.210`), B2 `284.07 tok/s` (`7.296 ms/rd`, `tau=2.073`), mean `287.29 tok/s` (`7.359 ms/rd`, `135.9 pass/s`, `+11.1%` pass/s).
- Trunk 4.0 bpw + 6.0 bpw EXL3 head: C1 `294.23 tok/s` (`7.240 ms/rd`, `tau=2.116`), C2 `287.96 tok/s` (`7.160 ms/rd`, `tau=2.062`), mean `291.10 tok/s` (`7.200 ms/rd`, `138.9 pass/s`, `+13.6%` pass/s).
- Trunk 4.0 bpw + 4.0 bpw EXL3 head: D1 `304.85 tok/s` (`7.229 ms/rd`, `138.3 pass/s`, `tau=2.174`, `+13.1%` pass/s).

8K concurrent `c=4` (`--batch 4`, 4 x 400 tokens, `slot3` pure-decode aggregate / `slot0` wall including sequential slot 1..3 prefills):
- `PLAIN c=4`: Baseline `480.31 tok/s` (`slot3`) / `365.12 tok/s` (`slot0`); Trunk 4.0 bpw `535.02 tok/s` (`+11.4%` pure decode) / `379.76 tok/s`; Trunk 4.0 bpw + 6.0 bpw head `547.57 tok/s` (`+14.0%` pure decode) / `386.08 tok/s`.
- `MTP3 c=4`: Baseline `572.37 tok/s` (`slot3`) / `397.03 tok/s` (`slot0`); Trunk 4.0 bpw `597.71 tok/s` (`+4.4%` pure decode) / `386.09 tok/s`; Trunk 4.0 bpw + 6.0 bpw head `583.66 tok/s` (`+2.0%` pure decode) / `386.57 tok/s`.

128K needle exact retrieval (`--max-context 131072 --mtp-depth 3`, 89,337 prompt tokens, expected `8492-ALPHA-9173`):
- Trunk 4.0 bpw + MXFP8 head: `found = true` (`pf = 5,926.5 ms`, `15,074 pp/s`, `dec = 220.49 tok/s`).
- Trunk 4.0 bpw + 6.0 bpw EXL3 head: `found = true` (`pf = 5,993.0 ms`, `14,907 pp/s`, `dec = 289.16 tok/s`, 16 rounds = `3.00 tok/rd`).
- Trunk 4.0 bpw + 4.0 bpw EXL3 head: `found = true` (`pf = 6,001.7 ms`, `14,885 pp/s`, `dec = 237.04 tok/s`).

`nsys` warm decode accounting (`plain c=1`, CUDA-Graphed, 64 warm tokens, 0 eager decode launches):
- Baseline MXFP8: 180 `mxfp8_planar_fused_t1` + 28 `mxfp8_planar_fused_rmsnorm` + 1 `mxfp8_planar_w8a16_f32` = `3.061 ms/tok` linear+head (`5.44 GB/tok` active: `0.97` MXFP4 experts + `3.48` MXFP8 trunk + `0.83` MXFP8 head + `0.16` router/misc).
- Trunk 4.0 bpw + 6.0 bpw EXL3 head: exact `201` `exl3_dense_gemm_kernel` calls/tok (`200` trunk + `1` `lm_head`, `2.161 ms/tok`), `201` PDL-overlapped `exl3_dense_prep_kernel` calls/tok (`0.195 ms/tok`), and `40` tiny MXFP8 calls/tok (`32` `gdp_db` + `8` `idx_wq_b`, `0.102 ms/tok`) = `2.458 ms/tok` linear+head (`-0.603 ms/tok`, `-19.7%` linear+head GPU time; `3.36 GB/tok` active: `0.97` MXFP4 experts + `1.66` EXL3 4.0 trunk + `0.60` EXL3 6.0 head + `0.13` exact small trunk).

## 6. Flagged Odd Numbers and Root Causes

- 8K prefill latency (`406 ms` overlay vs `344 ms` baseline, `-15%` pp/s): EXL3 prefill (`T > 32`) dequantizes weights to BF16 and runs BF16 cuBLAS GEMM, whereas lossless MXFP8 runs native FP8 block-scaled cuBLASLt GEMM (2x Tensor Core throughput). Decode gains (`+9.0%` to `+14.9%` plain, `+11.1%` to `+13.6%` MTP3 pass/s, `+11.4%` to `+14.0%` plain `c=4`) strictly outweigh the `+62 ms` 8K prefill delta.
- `MTP3 c=4` `slot0` wall-including-prefill (`386.6 tok/s` overlay vs `397.0 tok/s` baseline) vs `slot3` pure decode (`583.7-597.7 tok/s` overlay vs `572.4 tok/s` baseline): `slot 0`'s timer spans the 3 sequential 8K prefills of slots 1..3 (`3 x 61 ms = 183 ms` extra BF16 prefill time); pure decode (`slot3`) is faster for both overlays (`+4.4%` Trunk4, `+2.0%` Trunk4+Head6).
- Small shapes on 1,792 GB/s RTX PRO 6000 (`gdp_o` `3072x1536`, `routed_dn/up` `768x3072`): EXL3 `prep` + Split-K launch overhead (~3 us) makes sub-2.5 MB matrices slightly slower in isolation on RTX PRO 6000 (`6.5-8.2 us` vs MXFP8 `4.1-5.2 us`), while large matrices (`gdp_qkvz` `1.72x`, `dense_w1/w2` `1.48x`, `lm_head_6b` `1.35x`, `lm_head_4b` `1.88x`) dominate total decode time. On 273 GB/s DGX Spark, even small matrices remain bandwidth-bound.

## 7. Published Overlay Artifacts

Published on [`aktor-lab/NemoChonk-Nano-95B-A7B-Basalt`](https://huggingface.co/aktor-lab/NemoChonk-Nano-95B-A7B-Basalt) (reproducible via `tools/convert/nemochonk_trunk_overlay.py`):

- `nemochonk_trunk_exl3_4.0bpw.ncto` (`1,699,053,888` bytes, `1.70 GB`, SHA-256 `c659bd3ca390f64f0adc88deea6b5265b8f94ff2096732a45161ec93efbf0cf1`)
- `nemochonk_trunk_4.0bpw_head_6.0bpw.ncto` (`2,303,564,288` bytes, `2.30 GB`, SHA-256 `b2170234e54cf60b9c4bea557472296ad97e44eff5c23a1bf617c7ebcb8eebca`)
- `nemochonk_trunk_4.0bpw_head_4.0bpw.ncto` (`2,102,237,696` bytes, `2.10 GB`, SHA-256 `c1e0ab86e4751b5d112837cfb2f3559a8899089ac9eedb3022cfe1006b52c985`)
- `quant_summary.json` (`11,551` bytes, SHA-256 `c613638bdd1d317a0114d83f0e5c362e5f14b741c35892f84224d19ab3b4d1a2`)
