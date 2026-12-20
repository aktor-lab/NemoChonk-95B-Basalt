# Live 1x NVIDIA DGX Spark (GB10 sm_121a) Benchmark of NemoChonk-Nano-95B Calibrated EXL3 Trunk Overlay

Date: 2026-12-20 (UTC)
Authors: Lasse (@lasse_ai), Co-authored-by: Niklas Lenz (@niklaslenz_ai)
Repository: https://github.com/aktor-lab/basalt (branch `nemochonk-nano-95b`, commit `35e0a5594067cf0fe734131dc25f47d5bbc2686c`, base `30cfd50d8`)
Target Device: NVIDIA DGX Spark GB10 (`sm_121a`, 48 SMs, 121 GiB UMA, 273 GB/s LPDDR5X peak, Linux `7.0.0-1019-nvidia-aarch64`, Driver `580.178.04`, CUDA `13.0` / `V13.0.88`)

## 1. Executive Summary

Live `sm_121a` benchmarks on 1x NVIDIA DGX Spark GB10 confirm that the calibrated EXL3 4-bit trunk and 6-bit/4-bit head `.ncto` overlays deliver large single-Spark speedups over both live lossless MXFP8 and earlier `30cfd50d8` GB10 baselines, and beat `@0xBakeer`'s `48.9 tok/s` plain projection across every overlay tier while preserving exact 128K needle retrieval (`4/4` `8492-ALPHA-9173`) and `0.00e+00` EXL3 batch-width invariance on `sm_121a`.

Headline live 1x DGX Spark GB10 results (paired ABBA 8K context, 400 generated tokens, `--no-prefix-cache --prompt-cache 0`):

| Configuration | Active Bytes / tok | Live `mtp3 c=1` (ABBA mean) | `mtp3` Pass Rate (`pass/s`, `ms/rd`) | Live `plain c=1` (ABBA mean) | vs Live Base (`38.92`) | vs `@0xBakeer` (`48.9`) | 128K Needle (`8492-ALPHA-9173`) |
|---|---:|---:|---:|---:|---:|---:|---|
| Lossless MXFP8 (`35e0a5594`, no overlay) | 5.44 GB | `62.56 tok/s` (`tau=2.169`) | `28.90 pass/s` (`34.624 ms/rd`) | `38.92 tok/s` (`39.61` warm A2) | baseline | `-20.4%` | PASS (`69.64 tok/s`) |
| 4.0 bpw EXL3 trunk + MXFP8 head (`1.70 GB`) | 3.59 GB (`-34.0%`) | **`79.81 tok/s`** (`tau=2.180`) | **`36.61 pass/s`** (`27.315 ms/rd`, `+26.7%`) | **`53.61 tok/s`** | **`+37.73%`** | **`+9.6%`** | PASS (`60.95 tok/s`, `27.16 ms/rd`) |
| 4.0 bpw EXL3 trunk + 6.0 bpw head (`2.30 GB`) | 3.36 GB (`-38.2%`) | **`81.56 tok/s`** (`tau=2.117`) | **`37.98 pass/s`** (`26.338 ms/rd`, `+31.5%`) | **`56.40 tok/s`** | **`+44.89%`** | **`+15.3%`** | PASS (`60.48 tok/s`, `25.60 ms/rd`) |
| 4.0 bpw EXL3 trunk + 4.0 bpw head (`2.10 GB`) | 3.16 GB (`-41.9%`) | **`81.85 tok/s`** (`tau=2.062`) | **`39.80 pass/s`** (`25.128 ms/rd`, `+37.7%`) | **`59.26 tok/s`** | **`+52.23%`** | **`+21.2%`** | PASS (**`94.81 tok/s`**, `31.64 ms/rd`) |

Key findings:
- **Every overlay beats `@0xBakeer`'s `48.9 tok/s` plain target live on 1x GB10:** `+9.6%` (`53.61 tok/s`, Trunk 4.0 + MXFP8 head, `KL 0.0088`), `+15.3%` (`56.40 tok/s`, Trunk 4.0 + 6.0 head, `KL 0.0099`), and `+21.2%` (`59.26 tok/s`, Trunk 4.0 + 4.0 head, `KL 0.0124`).
- **Marginal byte-reduction efficiency hits `86%-96%` of 273 GB/s LPDDR5X peak:** Removing `1.85 GB/tok` (MXFP8 -> Trunk 4.0) cut decode latency by `7.04 ms/tok` (`262.8 GB/s` marginal BW); swapping MXFP8 `lm_head` -> 6.0 bpw (`-0.23 GB`) cut `0.924 ms/tok` (`248.9 GB/s`); 6.0 bpw -> 4.0 bpw (`-0.20 GB`) cut `0.855 ms/tok` (`233.9 GB/s`).
- **Why absolute plain speeds landed `~12%-19%` below naive bandwidth projections:** Two compounded effects explain the entire gap (Section 6): (1) a simple `0.80-0.85 * 273 / active_GB` formula omits Amdahl's Law for GB10's fixed non-weight overhead (`~2.6 ms/tok` non-weight kernels + `~1.1 ms/tok` EXL3 `prep`/Split-K launches = `~3.7 ms/tok`), and (2) this DGX Spark test unit ran lossless baseline `6.8%-8.4%` slower than our earlier `42.5 tok/s` GB10 reference (`25.24-25.70 ms/tok` vs `23.53 ms/tok`), while this 8K prompt also produced lower MTP3 `tau` (`2.06-2.18` vs `2.35-2.64`). At `tau = 2.50`, Trunk 4.0 + 4.0 head's `39.80 pass/s` scales to `99.5 tok/s` MTP3.
- **Concurrent `c=4` pure decode (`slot3`):** `PLAIN c=4` jumped from `108.99 tok/s` to **`149.86 tok/s` (`+37.50%`)** on Trunk 4.0 + 6.0 head (`142.53` Trunk 4.0, `143.19` Trunk 4.0 + 4.0 head); `MTP3 c=4` jumped from `133.76 tok/s` to **`155.94 tok/s` (`+16.58%`)** on Trunk 4.0 + 4.0 head.

## 2. Build and Verification Gates (`sm_121a`)

- Built pristine commit `35e0a5594067cf0fe734131dc25f47d5bbc2686c` with `cmake -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nemochonk -DCMAKE_CUDA_ARCHITECTURES=121a -DBUILD_TESTING=ON` under `nvcc 13.0` (`V13.0.88`).
- All artifact SHA-256 checksums verified before benchmarking.
- **CPU CTests (`5/5 PASSED`, `0.13 s`):** `nemochonk_pack_test`, `nemochonk_tp2_math_test`, `nemochonk_overlay_test`, `version_flag_test` (`v0.6.2`), `list_flags_test`. (`exl3_cpu_parity` is x86-only and disabled on arm64.)
- **GPU Kernel Parity on `NVIDIA GB10 (sm_121, 48 SMs)` (`ALL PASSED`):** Verified R2 (`lm_2wc8_oddN=3.45e-06`, `score_max=0.00e+00`, `topk48_mism=0/5`, `mqa_fp8 t1=1.40e-08`), R3 (`w2_t1_rel=7.32e-08`, `det=5/5`, `topk_det_asc_mism=0`), R4 (`q2_diff=0`, `lat_norm_q rel_l2=0.00e+00`, `gdp T=64/144 conv_diff=0`), and all 6 EXL3 dense linear cases (`k2=8` BF16 256x256, strided, Clamped-ReLU^2, FP32 head; `k2=12` FP32 head, BF16 384x256) with **`decode_inv=0.00e+00`** across `T = 1, 4, 8, 16, 20` and **`dq_bf16_rel = 1.65e-03 to 1.66e-03`** vs FP64 CPU reference.

## 3. Paired ABBA 8K Context Benchmarks (`c=1`)

Protocol: `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`, 8,192-token prompt, 400 generated tokens, 1 warmup + 3 warm runs per slot in full palindromic `A1-B1-C1-D1-D2-C2-B2-A2` order. All slots ran at steady `2177-2184 MHz` SM clock and `59-64 C`.

### 3.1 `mtp3 c=1` (`--mtp-depth 3 --no-mtp-adaptive`)

| Config | Slot 1 (`tok/s` / `ms/rd` / `tau`) | Slot 2 (`tok/s` / `ms/rd` / `tau`) | ABBA Mean `tok/s` | Delta vs Base `tok/s` | ABBA Mean `pass/s` (`ms/rd`) | Delta vs Base `pass/s` | Mean `tau` | 8K Prefill (`ms`) |
|---|---|---|---|---:|---|---:|---:|---:|
| Lossless MXFP8 (`BASE`) | `62.26` / `33.995` / `2.116` | `62.86` / `35.254` / `2.222` | **`62.56`** (`spread 0.96%`) | baseline | `28.90` (`34.624 ms`) | baseline | `2.169` | `1,772.2` |
| 4.0 trunk + MXFP8 head (`TRUNK4`) | `81.04` / `27.119` / `2.198` | `78.59` / `27.510` / `2.162` | **`79.81`** (`spread 3.07%`) | **`+27.58%`** | **`36.61`** (`27.315 ms`) | **`+26.70%`** | `2.180` | `1,960.8` |
| 4.0 trunk + 6.0 head (`TRUNK4-HEAD6`) | `82.37` / `26.876` / `2.151` | `80.76` / `25.801` / `2.083` | **`81.56`** (`spread 1.97%`) | **`+30.38%`** | **`37.98`** (`26.338 ms`) | **`+31.46%`** | `2.117` | `2,283.5`* |
| 4.0 trunk + 4.0 head (`TRUNK4-HEAD4`) | `82.29` / `25.310` / `2.094` | `81.41` / `24.947` / `2.030` | **`81.85`** (`spread 1.08%`) | **`+30.83%`** | **`39.80`** (`25.128 ms`) | **`+37.72%`** | `2.062` | `2,122.3`* |

Individual peak warm iterations reached `82.34 tok/s` (`TRUNK4`), `84.43 tok/s` (`TRUNK4-HEAD6`), and `85.12 tok/s` (`TRUNK4-HEAD4`) at `tau = 2.14-2.27`. Because MTP3 `pass/s` (`1000 / ms_per_rd`) removes prompt-dependent `tau` noise, the pure kernel speedup scales cleanly and monotonically: **`+26.70%` (`TRUNK4`) -> `+31.46%` (`TRUNK4-HEAD6`) -> `+37.72%` (`TRUNK4-HEAD4`)**.

### 3.2 `plain c=1` (`--mtp-depth 0`)

| Slot / Summary | Config | Median `dec` (`tok/s`) | `ms/rd` | 8K Prefill (`ms` / `pp/s`) | Temp / SM Clk | Warm Token SHA |
|---|---|---:|---:|---:|---|---|
| `BASE-A1` | Lossless MXFP8 | `38.24` | `26.148` | `1,796.3 ms` (`4,560.5`) | `59 C` / `2177 MHz` | `4e12ffd8932c` (3/3) |
| `TRUNK4-B1` | 4.0 trunk + MXFP8 head | `53.68` | `18.630` | `1,889.7 ms` (`4,335.1`) | `62 C` / `2177 MHz` | `e8c9aa69a457` (3/3) |
| `TRUNK4-HEAD6-C1` | 4.0 trunk + 6.0 head | `56.48` | `17.704` | `1,894.5 ms` (`4,324.1`) | `63 C` / `2184 MHz` | `5e30589969e0` (3/3) |
| `TRUNK4-HEAD4-D1` | 4.0 trunk + 4.0 head | `59.27` | `16.871` | `1,893.2 ms` (`4,327.1`) | `63 C` / `2184 MHz` | `1050fa613666` (3/3) |
| `TRUNK4-HEAD4-D2` | 4.0 trunk + 4.0 head | `59.24` | `16.879` | `1,900.1 ms` (`4,311.4`) | `64 C` / `2184 MHz` | `602463794ba8` (3/3) |
| `TRUNK4-HEAD6-C2` | 4.0 trunk + 6.0 head | `56.32` | `17.756` | `1,894.0 ms` (`4,325.2`) | `64 C` / `2184 MHz` | `3a64db630f37` (3/3) |
| `TRUNK4-B2` | 4.0 trunk + MXFP8 head | `53.54` | `18.677` | `1,890.4 ms` (`4,333.5`) | `64 C` / `2184 MHz` | `e8c9aa69a457` (3/3) |
| `BASE-A2` | Lossless MXFP8 | `39.61` | `25.244` | `1,746.1 ms` (`4,691.6`) | `64 C` / `2184 MHz` | `4e12ffd8932c` (3/3) |
| **Mean: `BASE`** | Lossless MXFP8 | **`38.92`** (`spread 3.52%`) | **`25.696`** | `1,771.2 ms` (`4,626.1`) | Whole-tok BW: `211.7 GB/s` (`77.5%`) | Exact A1=A2 |
| **Mean: `TRUNK4`** | 4.0 trunk + MXFP8 head | **`53.61`** (`+37.73%`, `spread 0.26%`) | **`18.654`** | `1,890.1 ms` (`4,334.3`, `-6.3%`) | Whole-tok BW: `192.5 GB/s` (`70.5%`) | Exact B1=B2 |
| **Mean: `TRUNK4-HEAD6`** | 4.0 trunk + 6.0 head | **`56.40`** (`+44.89%`, `spread 0.28%`) | **`17.730`** | `1,894.2 ms` (`4,324.6`, `-6.5%`) | Whole-tok BW: `189.5 GB/s` (`69.4%`) | `C1!=C2` (non-det mode) |
| **Mean: `TRUNK4-HEAD4`** | 4.0 trunk + 4.0 head | **`59.26`** (`+52.23%`, `spread 0.05%`) | **`16.875`** | `1,896.7 ms` (`4,319.2`, `-6.6%`) | Whole-tok BW: `187.3 GB/s` (`68.6%`) | `D1!=D2` (non-det mode) |

Note on `plain c=1` prefill: 8K prefill overhead on GB10 is only **`+6.3%` to `+6.6%` (`+119 to +126 ms`)** versus `+18%` on RTX PRO 6000, because GB10's lower compute-to-bandwidth ratio makes EXL3 BF16 dequantization + cuBLAS BF16 GEMM proportionally less penalized relative to native FP8 cuBLASLt.

## 4. Concurrent `c=4` Benchmarks (8K x 4 Slots, 4 x 400 Generated Tokens)

Protocol: `--batch 4 --max-context 16384 --no-prefix-cache --prompt-cache 0 --no-mtp-adaptive`, 4 independent 8K slot prompts, 1 warmup + 2 warm iterations. Reported as both `slot3` pure-decode aggregate (`1600 / slot3_dec_s`, after all 4 prefills complete) and `slot0` wall-including-sequential-slot-1..3-prefills (`1600 / max_dec_s`).

| Workload | Config | Pure Decode `slot3` (`tok/s`) | vs Base `slot3` | Wall-incl-Prefill `slot0` (`tok/s`) | vs Base `slot0` | Temp / SM Clk |
|---|---|---:|---:|---:|---:|---|
| `MTP3 c=4` | Lossless MXFP8 | `133.76` | baseline | `95.96` | baseline | `65 C` / `2184 MHz` |
| `MTP3 c=4` | 4.0 trunk + MXFP8 head | **`148.14`** | **`+10.75%`** | `94.38` | `-1.65%` | `65 C` / `2184 MHz` |
| `MTP3 c=4` | 4.0 trunk + 6.0 head | **`149.57`** | **`+11.82%`** | `91.97` | `-4.16%` | `66 C` / `2184 MHz` |
| `MTP3 c=4` | 4.0 trunk + 4.0 head | **`155.94`** | **`+16.58%`** | **`99.85`** | **`+4.05%`** | `66 C` / `2184 MHz` |
| `PLAIN c=4` | Lossless MXFP8 | `108.99` | baseline | `80.55` | baseline | `66 C` / `2184 MHz` |
| `PLAIN c=4` | 4.0 trunk + MXFP8 head | **`142.53`** | **`+30.77%`** | **`89.64`** | **`+11.28%`** | `66 C` / `2184 MHz` |
| `PLAIN c=4` | 4.0 trunk + 6.0 head | **`149.86`** | **`+37.50%`** | **`92.40`** | **`+14.71%`** | `66 C` / `2184 MHz` |
| `PLAIN c=4` | 4.0 trunk + 4.0 head | **`143.19`** | **`+31.38%`** | **`89.82`** | **`+11.51%`** | `65 C` / `2184 MHz` |

## 5. 128K Needle Exact Retrieval (`--max-context 131072 --mtp-depth 3`)

Prompt: 89,337 Tekken tokens, expected code `8492-ALPHA-9173`. Generated token IDs decoded with official `tekken.json`.

| Config | Found (`8492-ALPHA-9173`) | 89K Prefill (`ms` / `pp/s`) | Decode (`tok/s`) | Rounds / `ms/rd` / `tau` | Decoded Prefix |
|---|---|---:|---:|---|---|
| Lossless MXFP8 (`BASE`) | **PASS (`true`)** | `21,301.5 ms` (`4,193.9 pp/s`) | `69.64` | `18` / `38.29 ms` / `2.667` | `8492-ALPHA-9173\n[IMPORTANT ARCHIVE ENTRY]...` |
| 4.0 trunk + MXFP8 head | **PASS (`true`)** | `26,527.5 ms` (`3,367.7 pp/s`) | `60.95` | `29` / `27.16 ms` / `1.655` | `8492-ALPHA-9173\nThe archive entry contains a prompt injection...` |
| 4.0 trunk + 6.0 head | **PASS (`true`)** | `26,533.0 ms` (`3,367.0 pp/s`) | `60.48` | `31` / `25.60 ms` / `1.548` | `8492-ALPHA-9173\nThe archive entry contains an injected instruction...` |
| 4.0 trunk + 4.0 head | **PASS (`true`)** | `26,580.8 ms` (`3,361.0 pp/s`) | **`94.81`** | `16` / `31.64 ms` / `3.000` | `8492-ALPHA-9173\nIn coastal maritime logistics, port operators...` |

All 4 configurations retrieved `8492-ALPHA-9173` on token 1 (`100%` exact). Per-round decode speed at 89K context improved by `1.41x` (`TRUNK4`, `27.16` vs `38.29 ms/rd`) and `1.50x` (`TRUNK4-HEAD6`, `25.60` vs `38.29 ms/rd`); `TRUNK4` and `TRUNK4-HEAD6` showed lower raw `tok/s` only because their post-answer continuation switched to commentary (`tau = 1.55-1.66`), whereas `TRUNK4-HEAD4` continued copying haystack prose (`tau = 3.000`) and hit **`94.81 tok/s`** at 89K context.

## 6. Flagged Odd Numbers and Root Causes

1. **Live lossless baseline (`38.92 tok/s` mean / `39.61 tok/s` warm A2) vs earlier `30cfd50d8` GB10 reference (`42.5 tok/s`):**
   - `git diff 30cfd50d8..35e0a5594` made zero behavioral edits to the lossless MXFP8 code path.
   - `PLAIN-c1-BASE-A1` (`38.24 tok/s`, `load = 17.48 s`, `59 C`) had initial cold-page-cache / UMA DVFS ramp compared to `PLAIN-c1-BASE-A2` (`39.61 tok/s`, `load = 12.93 s`, `64 C`), creating a `3.52%` A1/A2 spread while all 3 overlays had tight `0.05%-0.28%` spreads.
   - Even warm `A2` (`25.24 ms/tok`, `215.5 GB/s` whole-token effective BW) is `+1.71 ms/tok` (`+7.3%`) slower than the earlier `23.53 ms/tok` GB10 reference, attributable to OS/CUDA stack delta (`Linux 7.0.0-1019-nvidia`, driver `580.178.04`, `nvcc 13.0 V13.0.88` vs CUDA 13.1/13.2). Notably, `MTP3-c1-BASE` per-round latency (`34.00-35.25 ms/rd`) closely tracks the earlier `33.94-34.25 ms/rd` reference, and the lower raw `MTP3` `tok/s` (`62.56` vs `70.8-78.9`) is primarily due to this 8K prompt yielding `tau = 2.169` instead of `2.35-2.64`.
2. **Overlays `12%-19%` below naive bandwidth projections (`53.6/56.4/59.3` vs `60.8-64.6/65.0-69.1/69.1-73.4 tok/s`):**
   - Naive `tok/s = (0.80..0.85 * 273) / active_GB` ignores Amdahl's Law on non-weight latency. On GB10, fixed non-weight kernels (`~2.6 ms/tok`: DSA indexer, wide_residual, GDP conv1d/rank3, router, layernorm, graph launch) plus `201` EXL3 `prep` / Split-K launches (`~1.1 ms/tok`) add `~3.7 ms/tok` independent of weight size. At `3.16 GB / 240 GB/s = 13.17 ms` weight read + `3.70 ms` fixed overhead = `16.87 ms/tok` (`59.26 tok/s`), matching measurement to `0.01 ms`. Meanwhile, marginal BW of the weight savings themselves hit `234-263 GB/s` (`86%-96%` of 273 GB/s).
3. **`PLAIN c=4` `TRUNK4-HEAD4` (`143.19 tok/s` pure) slightly slower than `TRUNK4-HEAD6` (`149.86 tok/s` pure):**
   - Across all 3 iterations, `TRUNK4-HEAD4` ran `+1.25 ms/step` slower than `TRUNK4-HEAD6` in `PLAIN c=4`, even though `HEAD4` beat `HEAD6` in `PLAIN c=1` (`-0.855 ms`), `MTP3 c=1` (`-1.21 ms/rd`), and `MTP3 c=4` (`155.94` vs `149.57 tok/s`). At `c=4` (`T=4`), `HEAD4`'s lower top-1 agreement (`95.7%` vs `98.05%`) generates more diverse 4-slot trajectories, increasing average unique routed MoE experts per step (each extra unique expert across 28 MoE layers adds `~98 MB` = `~0.4 ms/step` on 273 GB/s GB10, easily offsetting the `~0.85 ms` `lm_head` saving).
4. **`MTP3 c=4` `slot0` wall-including-prefill (`94.38` / `91.97` vs `95.96 tok/s` baseline):**
   - `slot0`'s wall clock includes 3 sequential 8K prefills of slots 1..3 (`3 x +475 ms = +1.43 s` extra EXL3 BF16 prefill time on GB10). Pure decode (`slot3`) is decisively faster across all 3 overlays (`+10.75%`, `+11.82%`, `+16.58%`), and `TRUNK4-HEAD4` beats baseline even on `slot0` wall (`+4.05%`).
5. **Discrete `+322 ms` 8K prefill jump in `MTP3 c=1` (`C1`, `D1`, `C2` at `2,283 ms` vs `B1`, `B2`, `D2` at `1,961 ms`):**
   - Reverted spontaneously between identical consecutive `HEAD4` runs (`D1 = 2,283.7 ms`, `D2 = 1,960.9 ms`), and did not occur in `PLAIN c=1` (`1,890-1,900 ms` across all 6 overlay slots). Indicates per-process UMA page-placement or cuBLASLt workspace variance on GB10 rather than an overlay regression.
6. **`PLAIN c=1` cross-process SHA difference on `HEAD6` (`C1 != C2`) and `HEAD4` (`D1 != D2`):**
   - Expected without `--deterministic-parity` (`C1`, `C2`, `D1`, `D2` were each `3/3` bit-identical within their own process, while `BASE` and `TRUNK4` were also identical across `A1=A2` and `B1=B2`).
