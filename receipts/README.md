# Receipts Index

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

Copies of the run reports, with local paths, hostnames, and internal job identifiers replaced by placeholders. Numbers are unchanged.

## Live 1x DGX Spark GB10 Dual-Arch Verification Receipts (`ed2958029`)

- [`SPARK2_SM121A_REPORT.md`](SPARK2_SM121A_REPORT.md) - live 1x NVIDIA DGX Spark GB10 (`sm_121a`, 121 GiB unified LPDDR5X, 100% resident, 8K palindromic ABBA vs shipped `35e0a5594`) verification of public HEAD `ed2958029` (including unified 5-lane `301ef7153`, Wave-2 `b95c6b305`, Wave-3 `c71730144`, PR #2 conversation parking and solo-slot reuse by MushroomMan321, `8c0fb6213`, `3cd95383e` Pixtral CUDA vision, and portable test/tool paths): `MTP-3 c=1` `t4h6` **`108.55 tok/s`** (`+31.42%` vs `82.59`, `tau=2.494`), `t4h4` **`96.62 tok/s`** (`+15.77%` vs `83.46`), `PLAIN c=1` `t4h6` **`71.25 tok/s`** (`+22.53%`) / `t4h4` **`71.20 tok/s`** (`+16.05%`), code `85.91` (`+12.02%`), JSON `117.02` (`+17.21%`), `c=4 PLAIN` `175.59` pure / `114.96` wall, `c=4 MTP-3` prose `169.74` pure / `119.50` wall, `c=4 MTP-3` mixed `149.15` pure / `98.03` wall, `128K` needle PASS (`118.08` `t4h6` / `116.73` `t4h4`, `4,330.6 pp/s`), 100% single-SHA warm `c=1` determinism across all 6 workloads, `5/5` ARM64 CPU CTests, GPU kernel parity PASS, and `7/7` E2E parity PASS (`262,144`-way KL vs `35e0a5594`: `6.770e-08` base, `3.382e-07` `t4h6`, `4.084e-07` `t4h4`).

## Wave-3 MTP-3 `c=1` Determinism Fix & Batched Shared16/TC DSA Receipts (`c71730144`)

- [`WAVE3_PRO6000_REPORT.md`](WAVE3_PRO6000_REPORT.md) - RTX PRO 6000 Blackwell (`sm_120a`, 600 W, 100% VRAM resident, 8K palindromic ABBA, `kv=16384`) results vs Wave-2 `b95c6b305`: `0/1,280` MTP-3 `c=1` greedy self-mismatches across same-proc, cross-proc, `--no-mtp-adaptive`, and adaptive runs on both `t4h6` and `t4h4` (down from `421/22` and `442/166`), `0` batched `c=4/8/16` self-mismatches, `0/2,560` Plain greedy mismatches vs `301ef7153`, `B1==B2` on `14/14` ABBA cells; batched DSA `shared16` split-K MQA (`1.70x-1.73x` faster) + TC `smallt` indexer (`1.89x-2.10x` faster, `0 B` extra VRAM, `0` to `-38 MiB`); paired 8K ABBA wins across all 10 batched cells (`+1.67%` to `+7.12%` tok/s) plus post-fix sanity ABBA (`t4h6-MTP3-c16 +6.35%` `1,535.28 tok/s` / `-5.65% ms/rd`, `t4h4-PLAIN-c8 +7.02%` `1,306.37 tok/s` / `-6.55% ms/rd`); `128K` needle PASS (`361.99` / `375.29 tok/s`); `compute-sanitizer` `memcheck`/`racecheck`/`synccheck` `0` errors / `0` hazards; dual-arch `sm_120a`/`sm_121a` compile + `5/5` CPU CTests + `4/4` repo hygiene PASS (live 1x DGX Spark `sm_121a` verification completed on superseding HEAD `ed2958029` in `SPARK2_SM121A_REPORT.md`).
- [`WAVE3_PRO6000_SUMMARY.json`](WAVE3_PRO6000_SUMMARY.json) - sanitized machine-readable summary of determinism gates, all 14 paired ABBA cells, post-fix sanity ABBA, `nsys` batched DSA attribution, `128K` needle checks, `compute-sanitizer` results, and dual-arch static portability gates.

## Wave-2 2-Stage Target LM Head & High-Batch Receipts (`b95c6b305`)

- [`WAVE2_PRO6000_REPORT.md`](WAVE2_PRO6000_REPORT.md) - RTX PRO 6000 Blackwell (`sm_120a`, 600 W, 100% VRAM resident, 8K palindromic ABBA, `kv=16384`) results across `c=1..16` (`t4h6` & `t4h4`, Plain & MTP-3) vs `301ef7153`: 2.24x-3.89x faster 262,144-row EXL3 target LM head (108.0 MiB shadow, `+108..132 MiB` extra VRAM, `100.0%` standalone recall `2,560/2,560`, `0/2,560` Plain greedy mismatches, automatic bypass & lazy `copy_logits()` fallback), 2.0x faster `c=16` Q8_0 draft screen (`742-747 -> 370-373 us/rd`), `t4h6` Plain `c=1` `264.81 -> 287.71 tok/s` (`+8.65%`), `t4h6` MTP-3 `c=1` `388.36 -> 407.03` (`+4.81%`), `t4h6` MTP-3 `c=16` `1,368.76 -> 1,440.80` (`+5.26%`), `t4h4` Plain `c=1` `274.15 -> 287.29` (`+4.79%`), `t4h4` MTP-3 `c=1` `-5.12%` `ms/rd`, `t4h4` MTP-3 `c=16` `1,424.83 -> 1,495.30` (`+4.95%`), `t4h4` Plain `c=16` `1,829.84 -> 1,868.07` (`+2.09%`), `128K` needle PASS on both overlays, dual-arch `sm_120a`/`sm_121a` compile + `5/5` CPU CTests + `4/4` repo hygiene PASS (live 1x DGX Spark `sm_121a` verification completed on superseding HEAD `ed2958029` in `SPARK2_SM121A_REPORT.md`).
- [`WAVE2_PRO6000_SUMMARY.json`](WAVE2_PRO6000_SUMMARY.json) - sanitized machine-readable summary of all 14 paired ABBA cells, `nsys` kernel attribution, 2,560-token recall audit, `128K` needle checks, and static portability gates.

## Unified 5-Lane Blackwell Optimization Receipts (`301ef7153`)

- [`UNIFIED_5LANE_PRO6000_REPORT.md`](UNIFIED_5LANE_PRO6000_REPORT.md) - RTX PRO 6000 Blackwell (`sm_120a`, 600 W, 100% VRAM resident) paired palindromic 8K ABBA benchmarks vs `35e0a5594` (`PLAIN c=1`: `226.20 -> 265.49 tok/s` `t4h6`, `231.72 -> 275.40 tok/s` `t4h4`; `MTP-3 c=1`: `295.52 -> 347.65` `t4h6` prose, `308.39 -> 363.22` `t4h4` prose, `295.02 -> 377.94` code pure, `361.94 -> 441.94` JSON pure; `c=4`: `672.79` pure PLAIN, `761.19` pure / `751.70` 3-slot floor MTP-3 prose, `738.92` pure MTP-3 mixed), 128K needle PASS (`16,061.5 pp/s`), 262,144-way E2E `KL = 3.492e-09` vs prior lane (`1.567e-07` vs BF16 ref), GPU parity, `25/25` `cuda-xray` `sm_120a -> sm_121a` `0/0 B` spills `PORTABLE`, `5/5` CPU CTests, `4/4` repo hygiene checks, and CPU-only `sm_121a` compile verification (live 1x DGX Spark verification completed on superseding HEAD `ed2958029` in `SPARK2_SM121A_REPORT.md`).
- [`UNIFIED_5LANE_PRO6000_SUMMARY.json`](UNIFIED_5LANE_PRO6000_SUMMARY.json) - sanitized machine-readable summary of paired ABBA metrics, 128K needle checks, E2E KL parity, and `25/25` static portability results.

## Calibrated EXL3 Trunk & Head Overlay Receipts (`35e0a5594`)

- [`DGX_SPARK_GB10_OVERLAY_REPORT.md`](DGX_SPARK_GB10_OVERLAY_REPORT.md) - live 1x DGX Spark GB10 (`sm_121a`) ABBA 8K benchmarks (`MTP-3`: `62.6 -> 81.9 tok/s`, `94.8 tok/s` at 89K ctx, `155.9 tok/s` pure decode at `c=4`; `Plain`: `38.9 -> 59.3 tok/s`, `149.9 tok/s` at `c=4`), 128K needle exact (`4/4`), GPU parity (`0.00e+00` invariance), and honest `~3.7 ms/tok` fixed GB10 overhead breakdown.
- [`TRUNK_OVERLAY_REPORT.md`](TRUNK_OVERLAY_REPORT.md) - RTX PRO 6000 96 GB (`sm_120a`, 600 W) calibration hygiene (`524,288` disjoint tokens, `0` 16-gram overlap), full-vocab 262,144-way KL frontier (`0.0088` / `0.0099` / `0.0124`, `100%` top-5 inclusion), ABBA 8K benchmarks (`MTP-3` `268.8 -> 304.9 tok/s`, `Plain` `201.4 -> 231.5 tok/s`), `c=4`, 128K needle exact (`289.2 tok/s`), and `nsys` byte accounting.

## Published Baseline Receipts

- [`PHASE4_UNIFIED_PRO6000_REPORT.md`](PHASE4_UNIFIED_PRO6000_REPORT.md) - unified `0ec719ed9` on RTX PRO 6000 96 GB, simulated 32 GB offload, Tier A/B parity (`KL = 3.229e-07`).
- [`SPARK1_GB10_REPORT.md`](SPARK1_GB10_REPORT.md) - initial DGX Spark GB10 128 GB baseline `e4cffd88c` (`33.6 / 53.4 tok/s`, `3.62 s` 8K TTFT, `96.1 / 117.5` c=4).
- [`PHASE3_REPORT.md`](PHASE3_REPORT.md) - `128K` and `256K` exact needle-in-a-haystack verification on RTX PRO 6000.
- [`PHASE2_REPORT.md`](PHASE2_REPORT.md) - initial pack conversion (`61,918,589,327` bytes) and resident baseline.

## Verified Unified DGX Spark GB10 Upgrade (`30cfd50d8`)

Single-binary unified verification on DGX Spark GB10 128 GB (`sm_121a`, `--tp 1`, `--no-prefix-cache --eos-ids 999999`, `temperature=0`, warm 8,192-token prompt, 1 warmup + 3 measured 200-token reps) plus CPU build, `9/9` CPU tests, `4/4` repo hygiene scripts, and `cuda-xray check --arch sm_121a --target-arch sm_120a` (`0/0 B` spills, `sm_120a: PASS`):

- **Tier A + R2/R3/R4 GPU Parity:** ALL 5/5 Tier A oracles + R2/R3/R4 kernels passed.
- **Tier B E2E Parity:** `top1 = 34`, `top64 KL = 5.693e-08`, **`262,144`-way `KL = 1.525e-07`** (`655x` below `1e-4`), `3/3` exact MTP3 (`[1073, 2731, 14852]`), `4/4` verify+rollback, `4510/4510` (100% VRAM hits).
- **Warm 8K Plain (`c=1`):** **`1,291.9 ms` (`1.29 s`, `6,341.0 pp/s`, `2.80x` faster than `3.62 s`)**, **`42.49 tok/s`** decode (`+26.5%` vs `33.6 tok/s`), `64,398 MiB` (`62.9 GiB`) free UMA, `1/3` bit-exact across 200 tokens (all 4/4 reps including warmup identical).
- **Warm 8K MTP3 (`c=1`):** **`1,328.7 ms` (`1.33 s`, `6,165.4 pp/s`)**, **`77.04 tok/s`** decode (`+44.3%` vs `53.4 tok/s`), `62,089 MiB` (`60.6 GiB`) free UMA.
- **Determinism (`--deterministic-parity`, 64 tokens):** `P=128` plain **`1/3` bit-exact** (confirming the `dsa_sparse_mqa_tc_fp8_stage` invalid-slot SMEM zero-fill fix), `8K` plain **`1/3` bit-exact** (`6/6` cross-process identical), warm `8K` MTP3 matched across runs (`1/3` on first run and `2/2` warm reps on second run; one cold-capture `rep0` differed on a single tie token at tok 41, tracked as a follow-up).

### Orthogonal Source Branch Receipts Unified into `30cfd50d8`

- **MoE `tile_m=256` + swapped `e4m3.e2m1` deterministic BF16 `W2` (zero `atomicAdd`):** `128K` prefill (`89,337` tok) `-1.171 s` (`5,112.5 pp/s`), `c=16` plain `313.0 tok/s` / MTP3 `287.9 tok/s`, `128K` plain decode `41.81 tok/s`, `262,144`-way `KL = 1.657e-07`.
- **L2-resident `S=8` superchunk factored `GDP WY + Scan + o_norm` + fused `wide_residual`/`latent_rmsnorm`/`layernorm` MXFP8 quant chains:** `-91.45 ms` warm 8K plain TTFT (`+6.11%` GM ABBA under standing GB10 clock cap), `-1.409 s` full `128,000`-tok prefill, `+404 MiB` free UMA at 8K (`+495 MiB` at 128K; GDP scratch `446.7 MB -> 5.6 MB`), `262,144`-way `KL = 1.690e-07`.
- **Determinism closure & `256K` 0-OOM:** `256K` 0-OOM plain (`40.25 tok/s`, `63,216 MiB` / `61.7 GiB` free UMA) and MTP3 (`58.47 tok/s`, `60,670 MiB` / `59.2 GiB` free UMA), `top64 KL = 7.683e-08`.
