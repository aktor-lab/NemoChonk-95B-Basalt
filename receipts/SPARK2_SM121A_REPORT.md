# NemoChonk-Nano-95B sm_121a GB10 Dual-Arch Verification Report (`ed2958029`)

- **Equal Collaborators:** Lasse (`@lasse_ai`) & Niklas Lenz (`@niklaslenz_ai`)
- **Date:** 2026-12-23
- **Host / Device:** NVIDIA DGX Spark (`aarch64`, 20 CPU cores, 121 GiB unified LPDDR5X) / `NVIDIA GB10` (`sm_121a`, driver `595.99.02`, CUDA `13.0.88`, `3003 MHz` max SM clock)
- **Execution Mode:** Managed single-GPU queue on a dedicated NVIDIA DGX Spark GB10 (`sm_121a`).
- **Pre-Merge Shipped Baseline Commit:** `35e0a5594` (`35e0a5594067cf0fe734131dc25f47d5bbc2686c`, clean detached checkout)
- **Live Public Candidate Commit:** `ed2958029` (`ed2958029a12cda7b577aa55df121579c87ff64e`, live `https://github.com/aktor-lab/basalt.git` branch `nemochonk-nano-95b` HEAD, clean checkout)
- **Scope Note (Superseding `301ef7153`):** Live public HEAD `ed2958029` supersedes the earlier unified 5-lane commit `301ef7153` evaluated on PRO 6000 (`UNIFIED_5LANE_PRO6000_REPORT.md`). In addition to all 5 unified lanes (`301ef7153`: EXL3 prep/GEMM/PDL, MXFP4 MoE PDL, wide/compact MTP optimizations, and Lane 3 GB10 non-weight decode fusions), `ed2958029` includes Wave-2 (`b95c6b305` 2-stage 1-bit EXL3 target LM head + high-batch Q8_0 screen; `c71730144` MTP-3 `c=1` determinism fix + batched shared16/TC DSA + sanitizer fixes), PR #2 (`90126bfb1` / `f42ff9e81` / `2e5e841cb` by MushroomMan321: conversation parking and solo-slot reuse), Wave-3 (`8c0fb6213` zero-SMEM MXFP8 MMA + 1-wave GDP prefill scan), in-engine Pixtral CUDA vision encoder (`0c6aca8a4` / `50f1d4da1` / `3cd95383e`), and portable test/tool paths (`ed2958029`).
- **Model & Overlays:** `<weights-dir>/NemoChonk-Nano-95B-A7B-Preview.basalt` (`61,918,589,327` bytes, 100% resident in unified memory, `0` offloaded experts) with published `t4h6` (`nemochonk_trunk_4.0bpw_head_6.0bpw.ncto`) and `t4h4` (`nemochonk_trunk_4.0bpw_head_4.0bpw.ncto`) overlays.
- **Build Configuration:** Native `sm_121a` (`-DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nemochonk -DCMAKE_CUDA_ARCHITECTURES=121a -DBUILD_TESTING=ON`), `Unix Makefiles` (`-j20`, since `ninja-build` is not installed on this host), 3m29s total for both commits (`CAND_BUILD_SEC=105`).
- **Disk Hygiene:** Maintained `203.08 GiB` to `205 GiB` free on `/` throughout staging, build, and benchmark execution (well above the `>= 120 GiB` floor).
- **Raw Receipts:** `<run-dir>/spark2_abba_results.json`

---

## 1. Headline Dual-Arch Summary: GB10 (`sm_121a`) vs PRO 6000 (`sm_120a`)

All 8K benchmarks use the locked prompt suite (`prompts.tgz.b64`, `code_8k.txt`, `json_8k.txt`) and paired 4-slot palindromic ABBA (`A1-B1-B2-A2`) with `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`.

| Workload | Overlay | Metric | GB10 `sm_121a` Shipped (`35e0a5594`) | GB10 `sm_121a` Live HEAD (`ed2958029`) | GB10 Delta | PRO 6000 `sm_120a` (`35e0a5594 -> 301ef7153`, `UNIFIED_5LANE_PRO6000_REPORT.md`) |
|---|---|---|---|---|---|---|
| `PLAIN c=1` | `t4h6` | tok/s (`ms/rd`, `tau`) | `58.15` (`17.199`, `1.000`) | **`71.25`** (`14.036`, `1.000`) | **`+22.53%`** (`-3.163 ms/rd`) | `226.20 -> 265.49` (`+17.37%`) |
| `PLAIN c=1` | `t4h4` | tok/s (`ms/rd`, `tau`) | `61.36` (`16.298`, `1.000`) | **`71.20`** (`14.046`, `1.000`) | **`+16.05%`** (`-2.253 ms/rd`) | `231.72 -> 275.40` (`+18.85%`) |
| `MTP-3 c=1` (prose) | `t4h6` | tok/s (`ms/rd`, `tau`) | `82.59` (`25.408`, `2.095`) | **`108.55`** (`23.034`, `2.494`) | **`+31.42%`** (`+10.31%` pass/s) | `295.52 -> 347.65` (`+17.64%`) |
| `MTP-3 c=1` (prose) | `t4h4` | tok/s (`ms/rd`, `tau`) | `83.46` (`23.817`, `2.001`) | **`96.62`** (`21.601`, `2.090`) | **`+15.77%`** (`+10.26%` pass/s) | `308.39 -> 363.22` (`+17.78%`) |
| `MTP-3 c=1` (code, pure) | `t4h6` | tok/s (`ms/rd`, `tau`) | `76.69` (`24.477`, `1.879`) | **`85.91`** (`20.725`, `1.780`) | **`+12.02%`** (`+18.11%` pass/s) | `295.02 -> 377.94` (`+28.11%`) |
| `MTP-3 c=1` (JSON, pure) | `t4h6` | tok/s (`ms/rd`, `tau`) | `99.84` (`27.633`, `2.758`) | **`117.02`** (`24.534`, `2.871`) | **`+17.21%`** (`+12.63%` pass/s) | `361.94 -> 441.94` (`+22.10%`) |
| `c=4 PLAIN` | `t4h6` | Pure (`s3`) / Wall (`s0`) | `155.16` / `105.59` (`25.778`, `1.001`) | **`175.59` / `114.96`** (`22.779`, `1.001`) | **`+13.17%` / `+8.88%`** (`+13.16%` pass/s) | `548.05->672.79` (`+22.76%`) / `387.11->447.69` (`+15.65%`) |
| `c=4 MTP-3` (prose) | `t4h6` | Pure (`s3`) / Wall (`s0`) | `151.83` / `108.94` (`44.476`, `1.789`) | **`169.74` / `119.50`** (`43.331`, `1.868`) | **`+11.79%` / `+9.70%`** (`+2.64%` pass/s) | `581.95->761.19` (`+30.80%`) / `387.46->466.34` (`+20.36%`) |
| `c=4 MTP-3` (mixed) | `t4h6` | Pure (`s3`) / Wall (`s0`) | `140.44` / `91.15` (`45.650`, `1.998`) | **`149.15` / `98.03`** (`47.479`, `2.074`) | **`+6.19%` / `+7.54%`** (see Section 5.3) | `536.40->738.92` (`+37.75%`) / `329.44->400.48` (`+21.56%`) |
| `128K Needle` | `t4h6` | `8492-ALPHA-9173` | - | **PASS** (`20,629.3 ms` pf, `4,330.6 pp/s`, `118.08 tok/s`, `23.912 ms/rd`, `tau=2.824`) | PASS | PASS (`5,562.2 ms` pf, `16,061.5 pp/s`, `262.30 tok/s`) |
| `128K Needle` | `t4h4` | `8492-ALPHA-9173` | - | **PASS** (`20,629.6 ms` pf, `4,330.5 pp/s`, `116.73 tok/s`, `24.188 ms/rd`, `tau=2.824`) | PASS | PASS (`5,569.8 ms` pf, `16,039.5 pp/s`, `341.15 tok/s`) |

Every 8K prefill latency also improved on `sm_121a` across all 6 `c=1` workloads (`1606.7 -> 1589.1 ms` `t4h6 PLAIN`, `1610.8 -> 1596.4 ms` `t4h4 PLAIN`, `1670.3 -> 1648.9 ms` `t4h6 MTP-3`, `1671.6 -> 1654.1 ms` `t4h4 MTP-3`, `1608.3 -> 1588.3 ms` code, `2113.8 -> 2080.8 ms` JSON).

---

## 2. Detailed sm_121a ABBA Slot Spread, Prefill, and SHA Determinism

| Workload | `A1 / A2` (`35e0a5594`) | `B1 / B2` (`ed2958029`) | 8K Prefill (`ms`, `BASE -> CAND`) | 8K Prefill (`pp/s`, `BASE -> CAND`) | Warm SHA Count (`BASE -> CAND`) |
|---|---|---|---|---|---|
| `T4H6-PLAIN` (`c=1`) | `58.27 / 58.02` | `71.26 / 71.23` | `1606.7 -> 1589.1` | `5098.9 -> 5155.2` | `1 (97dfe6e31ff6) -> 1 (c4e055ee87a3)` |
| `T4H4-PLAIN` (`c=1`) | `61.37 / 61.34` | `71.13 / 71.27` | `1610.8 -> 1596.4` | `5085.8 -> 5131.6` | `1 (a1a8c9d468de) -> 1 (9c1812eb0a92)` |
| `T4H6-MTP3` (`c=1`, prose) | `81.76 / 83.43` | `110.20 / 106.90` | `1670.3 -> 1648.9` | `4904.4 -> 4968.2` | `6 distinct -> 1 (c1ed137acaa6)` |
| `T4H4-MTP3` (`c=1`, prose) | `82.54 / 84.38` | `97.78 / 95.46` | `1671.6 -> 1654.1` | `4900.7 -> 4952.8` | `6 distinct -> 1 (53ee5d38e7dd)` |
| `CODE-MTP3-PURE` (`c=1`) | `79.25 / 74.13` | `86.09 / 85.72` | `1608.3 -> 1588.3` | `4843.6 -> 4904.6` | `4 distinct -> 1 (007da3112ff6)` |
| `JSON-MTP3-PURE` (`c=1`) | `99.56 / 100.12` | `117.25 / 116.79` | `2113.8 -> 2080.8` | `4503.4 -> 4574.6` | `1 (4d203a5d2f3d) -> 1 (4d203a5d2f3d)` |
| `C4-PLAIN` (`s3` pure) | `155.32 / 155.01` | `175.41 / 175.78` | (included in `s0` wall) | (included in `s0` wall) | n/a (`BGEN` batch) |
| `C4-MTP3` (`s3` pure) | `151.69 / 151.98` | `172.66 / 166.82` | (included in `s0` wall) | (included in `s0` wall) | n/a (`BGEN` batch) |
| `C4-MTP3-MIXED` (`s3` pure) | `139.09 / 141.80` | `148.58 / 149.71` | (included in `s0` wall) | (included in `s0` wall) | n/a (`BGEN` batch) |

---

## 3. Active GPU Telemetry and Memory Footprint (RSS / HWM)

Sampled at 1 Hz via `nvidia-smi` during warm decode iterations, with per-process `VmRSS` / `VmHWM` read from `/proc/<pid>/status` right before `QUIT`. Across all legs, GPU utilization held steady at `96%` median and SM clocks held tightly around `2457-2466 MHz` (no thermal throttling).

| Workload | Build | Median SM Clock | Power Median (Peak) | Temp Median (Peak) | Process RSS (Peak HWM) |
|---|---|---|---|---|---|
| `T4H6-PLAIN` (`c=1`) | `35e0a5594` / `ed2958029` | `2466` / `2463 MHz` | `52.6 (90.0)` / `56.8 (88.3) W` | `74 (83)` / `76 (81) C` | `52.14 (53.92)` / `52.25 (53.92) GiB` |
| `T4H4-PLAIN` (`c=1`) | `35e0a5594` / `ed2958029` | `2463` / `2463 MHz` | `53.4 (90.7)` / `56.9 (89.4) W` | `76 (82)` / `76 (81) C` | `51.96 (54.10)` / `52.07 (54.10) GiB` |
| `T4H6-MTP3` (`c=1`) | `35e0a5594` / `ed2958029` | `2463` / `2463 MHz` | `46.0 (89.2)` / `49.3 (89.9) W` | `74 (81)` / `74 (81) C` | `54.41 (55.86)` / `54.45 (55.87) GiB` |
| `T4H4-MTP3` (`c=1`) | `35e0a5594` / `ed2958029` | `2463` / `2463 MHz` | `46.5 (89.4)` / `49.0 (89.6) W` | `74 (80)` / `74 (82) C` | `54.21 (56.21)` / `54.26 (56.21) GiB` |
| `CODE-MTP3-PURE` (`c=1`) | `35e0a5594` / `ed2958029` | `2460` / `2463 MHz` | `45.8 (89.4)` / `48.7 (89.4) W` | `74 (80)` / `73 (81) C` | `54.31 (55.86)` / `54.41 (55.87) GiB` |
| `JSON-MTP3-PURE` (`c=1`) | `35e0a5594` / `ed2958029` | `2463` / `2463 MHz` | `52.4 (88.6)` / `62.2 (90.3) W` | `73 (80)` / `74 (80) C` | `54.31 (55.86)` / `54.41 (55.87) GiB` |
| `C4-PLAIN` (`t4h6`) | `35e0a5594` / `ed2958029` | `2457` / `2458 MHz` | `49.0 (90.0)` / `51.6 (90.4) W` | `77 (84)` / `78 (84) C` | `61.94 (61.94)` / `62.05 (62.05) GiB` |
| `C4-MTP3` (`t4h6`, prose) | `35e0a5594` / `ed2958029` | `2457` / `2463 MHz` | `52.4 (90.2)` / `55.0 (90.1) W` | `78 (85)` / `79 (86) C` | `64.62 (64.63)` / `64.41 (64.41) GiB` |
| `C4-MTP3-MIXED` (`t4h6`) | `35e0a5594` / `ed2958029` | `2457` / `2460 MHz` | `57.5 (89.9)` / `63.2 (90.1) W` | `79 (85)` / `80 (86) C` | `64.63 (64.64)` / `64.37 (64.39) GiB` |
| `128K Needle` (`t4h6`) | `ed2958029` | `2418 MHz` | `84.5 (88.7) W` | `83 (87) C` | `55.11 (55.86) GiB` |
| `128K Needle` (`t4h4`) | `ed2958029` | `2418 MHz` | `84.9 (89.3) W` | `83 (86) C` | `54.93 (56.21) GiB` |

Note that `ed2958029` maintains virtually identical memory footprint (`+0.11 GiB` for the 108 MiB 2-stage 1-bit LM head screen on `c=1`, and `-0.22 GiB` lower RSS on `c=4 MTP-3`).

---

## 4. Verification, Parity, and Smoke Gates on Live sm_121a

1. **ARM64 CPU CTests (`5/5` PASS in `0.12 s`):**
   - `nemochonk_pack_test`, `nemochonk_tp2_math_test`, `nemochonk_cpu_offload_oracle_test`, `nemochonk_overlay_test`, `nemochonk_vision_plan_test`.
2. **Live `sm_121a` CLI + Generation Smoke Test (`PASS`):**
   - `basalt --version`: `v0.6.2`; `basalt --list-flags`: `102` flags.
   - Live `t4h6` MTP-3 generation on `"The capital of France is"` (`load=9.77s`, `pf=24.9ms`, `dec=368.8ms`, 32 tokens in 18 rounds, `11300/11300` expert hits, `0` offloaded): `" Paris. It is the largest city in France and is known for its rich history, culture, and landmarks such as the Eiffel Tower and the Louvre Museum. Paris"`.
3. **Full GPU Kernel Parity (`nemochonk_gpu_parity_test --golden <golden-dir>`, `PASS` in `1.90 s`):**
   - `ALL 5/5 TIER A ORACLES + R2/R3/R4 + EXL3 + ARGMAX + ITEM140 FUSIONS PASSED` on `NVIDIA GB10 (sm_121)`.
   - All `9/9` EXL3 shapes: `decode_inv = 0.00e+00`.
   - Wave-2 EXL3 LM head screen (`k2=8` and `k2=12`): `exact_ref_match = OK`, `batch_inv = PASS`.
   - MoE determinism (`T=2,4,8,12,16,20`): `det_inv = 0.00e+00`.
   - Split-vocab deterministic `argmax_f32` (`V=262144`): `T=1` `17.19 -> 3.97 us` (`4.33x`, `264 GB/s`), `T=4` `17.60 -> 4.36 us` (`4.03x`, `962 GB/s`), `T=8` `17.72 -> 6.41 us` (`2.76x`, `1308 GB/s`), `T=12` `17.73 -> 8.90 us` (`1.99x`, `1413 GB/s`), bit-exact parity.
   - Item 140 fusions: `[item140_gdp] ring_diff=0.00e+00 batch0_diff=0.00e+00`, `[item140_moe] reduce_rmsnorm_det t1=0.00e+00 t4=0.00e+00`, `[item140_dsa] fused_prep(kv=0,ik=0,qf=0,we=0) s48_rel=0.00e+00 topk8k_mism=0`, `[item140_ops] arg_mism=0 prob_diff=1.19e-07`.
   - Wave-2 DSA bit-invariance + batched shared16/TC indexer (`5/5` PASS, `diffs=0`, `bit_diffs=0`).
4. **E2E Parity vs `35e0a5594` and BF16 Resident Reference (`nemochonk_e2e_parity_test`, `7/7` PASS):**
   - `35e0a5594` base vs BF16 ref: **PASSED** (`top1=34`, `top64 KL=5.693e-08`, `262,144-way KL=1.525e-07`, `MTP=[1073, 2731, 14852]`, `verify+rollback=4/4`, `100.0%` expert hits).
   - `ed2958029` base vs BF16 ref: **PASSED** (`top1=34`, `top64 KL=1.945e-07`, `262,144-way KL=3.405e-07`, `MTP=[1073, 2731, 14852]`, `verify+rollback=4/4`, `100.0%` expert hits).
   - `ed2958029` base vs `35e0a5594` base: **PASSED** (`top1=34`, `top64 KL=6.183e-08`, **`262,144-way KL=6.770e-08`**, `MTP=[1073, 2731, 14852]`, `verify+rollback=4/4`).
   - `ed2958029` `t4h6` vs `35e0a5594` `t4h6`: **PASSED** (`top1=34`, `top64 KL=1.159e-07` vs `35e0a5594`'s `3.634e-07`, **`262,144-way KL=3.382e-07`**, `MTP=[1073, 2731, 14852]`, `verify+rollback=4/4`).
   - `ed2958029` `t4h4` vs `35e0a5594` `t4h4`: **PASSED** (`top1=34`, `top64 KL=3.498e-07` vs `35e0a5594`'s `6.279e-07`, **`262,144-way KL=4.084e-07`**, `MTP=[1073, 2731, 14852]`, `verify+rollback=4/4`).
5. **128K Needle (`8492-ALPHA-9173`, `PASS` on both overlays):**
   - `t4h6`: `n_prompt=89,337`, `pf=20,629.3 ms` (`4,330.6 pp/s`), `dec=118.08 tok/s` (`23.912 ms/rd`, `tau=2.824`), exact match `"8492-ALPHA-9173..."`.
   - `t4h4`: `n_prompt=89,337`, `pf=20,629.6 ms` (`4,330.5 pp/s`), `dec=116.73 tok/s` (`24.188 ms/rd`, `tau=2.824`), exact match `"8492-ALPHA-9173..."`.

---

## 5. Honest Catches and Engineering Observations

1. **`t4h6` Matches `t4h4` Speed on PLAIN `c=1` (`71.25` vs `71.20 tok/s`):**
   - On `35e0a5594`, `t4h4` beat `t4h6` by `0.90 ms/rd` (`61.36` vs `58.15 tok/s`) because every decode step streamed the full 262,144-row EXL3 LM head (`6.0 bpw` vs `4.0 bpw`) across GB10's LPDDR5X bus. On `ed2958029`, Wave-2's 2-stage 1-bit EXL3 target LM head screen (`b95c6b305`, top-48 blocks) shrinks the full-precision LM head pass to a tiny candidate subset, eliminating the bandwidth gap (`14.036` vs `14.046 ms/rd`) so users get `6.0 bpw` LM head quality at `4.0 bpw` speed.
2. **MTP-3 `c=1` Determinism Fixed on `sm_121a` (`c71730144`):**
   - On `35e0a5594`, `T4H6-MTP3` and `T4H4-MTP3` produced 6 distinct output SHAs across 6 warm runs (and 4 distinct SHAs across 4 warm runs on `CODE-MTP3-PURE`). On `ed2958029`, every single `c=1` workload produced 100% single-SHA determinism across all warm runs (`c1ed137acaa6` for `t4h6` prose, `53ee5d38e7dd` for `t4h4` prose, `007da3112ff6` for code, and exact match `4d203a5d2f3d` with `35e0a5594` on JSON). On `T4H6-MTP3`, the deterministic trajectory also lifted acceptance (`tau=2.095 -> 2.494`), compounding with the `-2.374 ms/rd` (`+10.31%` pass/s) kernel speedup to yield `+31.42%` tok/s.
3. **`C4-MTP3-MIXED` `pure_ms_per_rd` Metric Nuance (`45.650 -> 47.479 ms/rd` Despite `+6.19%` Pure / `+7.54%` Wall Speedup):**
   - On `35e0a5594`, slot 3 ran `186-192` windows (`tau=1.56-1.61`), trailing ~35 solo (`B=1`, `~23 ms/rd`) tail rounds after slots 0-2 had already completed (`111, 153, 155` windows), pulling down `slot3_ms / slot3_windows`. On `ed2958029`, slot 3 completed in `165-173` windows (`tau=1.73-1.82`), aligned with slot 1 (`166-170` windows), so slot 3 ran almost entirely at higher concurrency (`B=2..4`) and still finished `~500 ms` earlier (`8,045 ms` vs `8,545 ms`), raising both pure (`140.44 -> 149.15 tok/s`, `+6.19%`) and wall (`91.15 -> 98.03 tok/s`, `+7.54%`) throughput. Similarly, on `C4-MTP3` prose, `CAND-B1` iter 2 had slot 3 finish ahead of slot 1 (`206` vs `237` windows), creating a `172.66 vs 166.82 tok/s` `s3` spread while `wall_s0` stayed rock-steady (`119.57 / 119.44 tok/s`).
4. **Compact-GPU (`sm_121a`, 48 SMs) vs Wide-GPU (`sm_120a`, 188 SMs) `c=4` Behavior:**
   - On PRO 6000 (`1.8 TB/s`, 188 SMs), `c=4 MTP-3` (`761.19` pure) strongly outperforms `c=4 PLAIN` (`672.79` pure). On GB10 (48 SMs, unified LPDDR5X), `c=4 PLAIN` (`175.59` pure, `22.779 ms/rd`) edges out `c=4 MTP-3` (`169.74` pure, `43.331 ms/rd`) on pure decode because `B=4` MTP-3 verification (`T=12..16`) saturates GB10's smaller compute/bandwidth envelope, though `c=4 MTP-3` still leads on wall tok/s (`119.50` vs `114.96`) and both modes improve substantially over `35e0a5594` (`+13.17%` and `+11.79%` pure).
5. **Toolchain and E2E Path Notes:**
   - `ninja-build` is not installed on this host; builds used CMake `Unix Makefiles` (`-j20`) cleanly in `3m29s`.
   - Baseline `35e0a5594`'s `nemochonk_e2e_parity_test` required `--golden .../golden/tier_b` directly (failing with `cannot open .../golden/last_top64_ids.bin` when passed the parent `golden/` directory, which `ed2958029` auto-resolves). Follow-up E2E verification ran all 6 direct `--golden .../golden/tier_b` E2E parity checks cleanly (`PASSED`).
