<div align="center">
  <img src="assets/preview-banner.png" alt="Mistral NemoChonk-Nano-95B on Basalt - Lasse (@lasse_ai) & Niklas Lenz (@niklaslenz_ai)" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab/NemoChonk-Nano-95B-A7B-Basalt"><img src="https://img.shields.io/badge/Hugging_Face-Basalt_Pack_%2B_Overlays-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Basalt Pack and Overlays" /></a>
  <a href="https://x.com/AktorLab"><img src="https://img.shields.io/badge/@AktorLab-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@AktorLab" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

# NemoChonk-Nano-95B on Basalt

**Equal Collaborators:** **Lasse ([`@lasse_ai`](https://x.com/lasse_ai))** & **Niklas Lenz ([`@niklaslenz_ai`](https://x.com/niklaslenz_ai))**

Run Mistral AI's **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (95B total / 7B active MoE, 1M max context, built-in MTP3 drafter, and in-engine Pixtral CUDA vision via `--vision dynamic`) locally on **NVIDIA Blackwell (`sm_120` / `sm_121`)**, verified on a single **DGX Spark GB10 128 GB** and **RTX PRO 6000 96 GB**, plus a **simulated 32 GB VRAM cap** using async CPU expert offload.

Ships as a **single `.basalt` pack** (`NemoChonk-Nano-95B-A7B-Preview.basalt`, `61.92 GB`, bit-exact MXFP4 routed experts + planar MXFP8 linear projections + bundled `tekken.json` v15 tokenizer & sequential MoE MTP3 drafter) plus **optional Hessian-calibrated EXL3 `.ncto` trunk/head overlays** (`1.70-2.30 GB`, `--trunk-overlay`) that cut active per-token weight traffic by up to **`-41.9%`** (`5.44 -> 3.16 GB/tok`) without modifying the lossless base pack.

> [!IMPORTANT]
> **Hardware & Prerequisites:** Requires **NVIDIA Blackwell (`sm_120` / `sm_121`)**, **CUDA 13.0+**, **CMake 3.24+**, **Ninja** (or Make), **GCC 13+**, **Python 3.10+**, and **>= 65 GB free disk** (for the `61.92 GB` pack + `1.7-2.3 GB` overlay; `>= 130 GB` if converting locally from the raw Hugging Face checkpoint). Pre-Blackwell GPUs are unsupported.

---

## In-Engine Pixtral CUDA Vision & Serving Stability (Commit `db8d96244`, Building on `ed2958029` and `3cd95383e`)

Commit `db8d96244` on [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) (`nemochonk-nano-95b`) builds on `ed2958029` (portable test/tool paths), `3cd95383e` (in-engine Pixtral CUDA vision), and PR #2 by MushroomMan321 (conversation parking and solo-slot reuse), with **zero pack re-download** and six user-reported stability and serving fixes verified live on 1x NVIDIA DGX Spark GB10:

- **One-flag launch with explicit context:** `./bin/basalt serve NemoChonk-Nano-95B-A7B-Preview.basalt --max-context 65536 --vision dynamic` reads all **276 bundled BF16 Pixtral encoder and projector tensors (`3.11 GiB` / `3.34 GB`)** directly in place from `vision/pixtral` (+ `vision/pixtral.index`) inside `NemoChonk-Nano-95B-A7B-Preview.basalt`. Omitting `--max-context` defaults to `8192` tokens; pass `--max-context 65536` or `--max-context 131072` (up to `1048576` depending on memory) for long context.
- **Automatic single-copy unified memory on integrated GPUs (GB10):** On integrated/unified-memory GPUs (`cudaDevAttrIntegrated != 0`), `--vision dynamic` automatically keeps a **single expert copy** (`main card 512, RAM 0`) instead of duplicating experts across host RAM + GPU memory, cutting GB10 unified memory from **`107.32 GiB`** peak (`76.16 s` load) down to **`73.05 GiB`** ready / **`76.46 GiB`** peak during live vision (`8.48 s` load, `--parallel 4 --max-context 65536`) and **`62.88 GiB`** at `--max-context 131072` (default parallel). Explicit `--resident-budget-gib` overrides and discrete-GPU host-RAM/VRAM lending (e.g., RTX PRO 6000 or 32 GB cards) remain preserved.
- **Zero idle VRAM overhead:** Vision weights and work buffers are staged on demand during image encoding and released immediately in `images_done()`, leaving **`0 MiB` idle VRAM overhead** between multimodal turns.
- **Bit-accurate PyTorch FP32 reference parity:** Verified **`cos=1.0000000`** against PyTorch FP32 reference outputs (**`rel_l2=3.53e-6` to `2.24e-5`**) across the 30-layer Pixtral ViT (2D axial RoPE, bidirectional attention, SwiGLU FFN, 2x2 patch merger, GELU-tanh adapter, and Tekken v15 `[IMG_BREAK]` / `[IMG_END]` layout).
- **Dynamic expert lending for 32 GB+ discrete GPUs:** On tight-VRAM discrete GPUs, `--vision dynamic` enables segmented `ExpertTier` lending during image encoding and automatically restores evicted experts, rebuilds GPU expert tables, and invalidates cached trunk CUDA Graphs via `tier_epoch_` in `images_done()` (**`31,138 MiB` peak VRAM** in simulated 32 GB testing).
- **Tool calling, `json_schema` + `tools`, `--no-grammar`, and `/health` fixes (`db8d96244`):**
  - Tool calling uses JSON-object arguments (`json_args = true` in `tool_form()`), fixing HTTP 400 `"grammar: undefined rule"` across single-tool, multi-tool, nested JSON args, `strict: true/false`, and `tool_choice`.
  - Implements `NemoChonkSession::resample_row()` (safe with concurrency, MTP, TP, and lazy 2-stage screened head) and isolates failed grammar redraws or logprob errors to the single failing request instead of exiting code 1 and killing sibling concurrent requests.
  - `--no-grammar` disables grammar on ALL requests (including `strict: true` tools) and returns HTTP 400 citing `--no-grammar` for JSON structured `response_format` (`json_schema` / `json_object`).
  - `/health` returns HTTP `503 Service Unavailable` with `{"status": "loading", "loaded": false}` until model loading completes, transitioning to HTTP `200 OK` with `{"status": "ok", "loaded": true}`.
- **Default text-only unchanged:** Omitting `--vision` (`--vision off`) remains the default text-only mode with identical placement, speed, and zero extra VRAM.

---

## Live 1x NVIDIA DGX Spark GB10 Dual-Arch Verification (Commit `ed2958029`)

Commit `ed2958029` (`ed2958029a12cda7b577aa55df121579c87ff64e`) on [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) (`nemochonk-nano-95b`) adds portable test and tool paths on top of `3cd95383e` (in-engine Pixtral CUDA vision), `8c0fb6213` (zero-SMEM MXFP8 MMA + 1-wave GDP prefill scan), **PR #2 by MushroomMan321** (`90126bfb1` / `f42ff9e81` / `2e5e841cb`: conversation parking and solo-slot reuse), Wave-3 (`c71730144`), Wave-2 (`b95c6b305`), and unified 5-lane (`301ef7153`). Verified live on 1x **NVIDIA DGX Spark GB10** (`sm_121a`, 121 GiB unified LPDDR5X, 100% resident, `0` offloaded experts) in paired 4-slot palindromic 8K ABBA (`A1-B1-B2-A2`, `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`, `temperature=0`) against shipped `35e0a5594` (see [`receipts/SPARK2_SM121A_REPORT.md`](receipts/SPARK2_SM121A_REPORT.md)):

| Workload | Overlay | Metric | Shipped (`35e0a5594`) | Live HEAD (`ed2958029`) | GB10 Delta |
|---|---|---|---:|---:|---:|
| `MTP-3 c=1` (prose) | `t4h6` | tok/s (`ms/rd`, `tau`) | `82.59` (`25.408`, `2.095`) | **`108.55`** (`23.034`, `2.494`) | **`+31.42%`** (`+10.31%` pass/s) |
| `MTP-3 c=1` (prose) | `t4h4` | tok/s (`ms/rd`, `tau`) | `83.46` (`23.817`, `2.001`) | **`96.62`** (`21.601`, `2.090`) | **`+15.77%`** (`+10.26%` pass/s) |
| `PLAIN c=1` | `t4h6` | tok/s (`ms/rd`) | `58.15` (`17.199`) | **`71.25`** (`14.036`) | **`+22.53%`** (`-3.163 ms/rd`) |
| `PLAIN c=1` | `t4h4` | tok/s (`ms/rd`) | `61.36` (`16.298`) | **`71.20`** (`14.046`) | **`+16.05%`** (`-2.253 ms/rd`) |
| `MTP-3 c=1` (code, `--suffix-draft 0`) | `t4h6` | tok/s (`ms/rd`, `tau`) | `76.69` (`24.477`, `1.879`) | **`85.91`** (`20.725`, `1.780`) | **`+12.02%`** (`+18.11%` pass/s) |
| `MTP-3 c=1` (JSON, `--suffix-draft 0`) | `t4h6` | tok/s (`ms/rd`, `tau`) | `99.84` (`27.633`, `2.758`) | **`117.02`** (`24.534`, `2.871`) | **`+17.21%`** (`+12.63%` pass/s) |
| `c=4 PLAIN` | `t4h6` | Pure (`s3`) / Wall (`s0`) | `155.16` / `105.59` | **`175.59` / `114.96`** | **`+13.17%` / `+8.88%`** |
| `c=4 MTP-3` (prose) | `t4h6` | Pure (`s3`) / Wall (`s0`) | `151.83` / `108.94` | **`169.74` / `119.50`** | **`+11.79%` / `+9.70%`** |
| `c=4 MTP-3` (mixed) | `t4h6` | Pure (`s3`) / Wall (`s0`) | `140.44` / `91.15` | **`149.15` / `98.03`** | **`+6.19%` / `+7.54%`** |
| `128K` Needle (`8492-ALPHA-9173`) | `t4h6` / `t4h4` | Exact Retrieval | - | **PASS** (`118.08` / `116.73 tok/s`, `4,330.6 pp/s`) | PASS |

- **`t4h6` matches `t4h4` on Plain `c=1` (`71.25` vs `71.20 tok/s`):** Wave-2's 2-stage 1-bit EXL3 target LM head screen shrinks the full-precision 262,144-row pass to the top-48 blocks, giving `6.0 bpw` LM head quality at `4.0 bpw` speed on GB10 (`14.036` vs `14.046 ms/rd`).
- **100% single-SHA warm `c=1` determinism & E2E parity on `sm_121a`:** All 6 `c=1` workloads produced a single warm SHA across all runs (down from 6 distinct SHAs on `t4h6`/`t4h4` MTP-3 and 4 on code on `35e0a5594`, plus exact SHA match `4d203a5d2f3d` on JSON). `5/5` ARM64 CPU CTests, full GPU kernel parity (`decode_inv = 0.00e+00`), and `7/7` E2E parity checks PASS (`262,144`-way KL vs `35e0a5594`: **`6.770e-08`** base, **`3.382e-07`** `t4h6`, **`4.084e-07`** `t4h4`; `3.405e-07` base vs BF16 ref).
- **Compact-GPU (`sm_121a`, 48 SMs) vs wide-GPU (`sm_120a`, 188 SMs) `c=4` note:** On GB10, `c=4 PLAIN` (`175.59` pure) edges out `c=4 MTP-3` (`169.74` pure) on pure decode because `B=4` MTP-3 verify saturates 48 SMs, while `c=4 MTP-3` still leads on wall tok/s (`119.50` vs `114.96`). RTX PRO 6000 (`sm_120a`) headline numbers below remain attributed to `c71730144` (Wave-3) and `301ef7153` (unified 5-lane) and were not re-measured on `ed2958029`.

---

## Wave-3 MTP-3 `c=1` Determinism Fix & Batched Shared16/TC DSA (Commit `c71730144`)

Commit `c71730144` on [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) (`nemochonk-nano-95b`, parent `b95c6b305`) resolves the pre-existing `c=1` MTP-3 greedy self-nondeterminism, accelerates batched sparse attention and indexing with `0 B` extra VRAM, and clears all `compute-sanitizer` hazards across the NemoChonk GPU parity suite (100% compatible with the published `t4h6` and `t4h4` `.ncto` overlays and lossless MXFP8 pack):

1. **Track 1 - MTP-3 `c=1` Greedy Determinism Fix (`0/1,280` self-mismatches):** unified trunk `T = 1..8` dispatch across all 5 batch-width boundaries (MXFP4 MoE MMA, MXFP8 linear MMA, DSA solo `S=64`/`S=48` split-K, DSA TC `smallt` indexer, and BF16 GEMV to `T <= 8`) when `mtp_depth > 0`, while keeping `Plain c=1` (`mtp_depth == 0`) untouched (`0/2,560` Plain greedy mismatches vs `301ef7153`) and keeping the fixed `B = 1` MTP drafter (`mtp.0.`) MoE on W4A16. Also fixed a latent uninitialized `y_lat_accum_` read in `finish_moe_routed` on un-overlaid MXFP8 trunk weights at `T = 2..4`. Result: **`0/1,280` MTP-3 `c=1` self-mismatches** across same-process, cross-process, `--no-mtp-adaptive`, and adaptive runs on both `t4h6` and `t4h4` (down from `421/22` and `442/166`), **`0` batched `c=4/8/16` self-mismatches**, and **`B1 == B2` on `14/14` ABBA cells**.
2. **Track 2 - Batched DSA `shared16` Split-K MQA (`1.70x-1.73x` faster) & TC `smallt` Indexer (`1.89x-2.10x` faster, `0 B` extra VRAM):** added thin batched wrappers reusing the shared-16-Q-head double-buffered split-K stage (`S=32` for `T <= 16`, `S=16` for `T = 17..32`, `S=8` for `T = 33..64`, fitting inside the existing 512 split slots per head with `0` to `-38 MiB` VRAM delta) and TC E4M3 `smallt` batched indexer score kernel.
3. **Sanitizer Hardening (`0` errors, `0` hazards):** verified `0` errors / `0` hazards under `compute-sanitizer` `memcheck`, `racecheck`, and `synccheck` on `nemochonk_gpu_parity_test --self-contained` (including `n_tok = {8, 5, 7, 6}` multi-iteration batched TC indexer coverage).

### Verified Live 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 600 W, 8K Palindromic ABBA, `kv=16384`, vs Wave-2 `b95c6b305`)

Measured on `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (600 W, 96 GB GDDR7, 100% VRAM resident), 4-slot palindromic ABBA (`A1-B1-B2-A2`), warm 8K prompt, `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`, `temperature=0`. Every batched cell across `c=4, 8, 16` (`t4h6` & `t4h4`, Plain & MTP-3) improved **`+1.67%` to `+7.12%` tok/s** (see [`receipts/WAVE3_PRO6000_REPORT.md`](receipts/WAVE3_PRO6000_REPORT.md) for the full 14-cell table and post-fix sanity ABBA):

| Workload | Overlay | Wave-2 (`b95c6b305`) tok/s (`ms/rd`) | Wave-3 (`c71730144`) tok/s (`ms/rd`) | Delta | VRAM Delta | `B1==B2` |
|---|---|---:|---:|---:|---:|:---:|
| `MTP-3 c=1` | `t4h6` | `411.37` (`6.013`, `A_det=False`) | **`396.35` (`5.852`)** | **`-2.67%` ms/rd** (`-3.65%` tok/s)* | `-34 MiB` | **PASS** |
| `MTP-3 c=4` | `t4h6` | `716.98` (`7.858`) | **`755.98` (`7.507`)** | **`+5.44%`** (`-4.47%` ms/rd) | `-30 MiB` | **PASS** |
| `PLAIN c=8` | `t4h6` | `1,155.46` (`6.924`) | **`1,188.62` (`6.730`)** | **`+2.87%`** (`-2.79%` ms/rd) | `-32 MiB` | **PASS** |
| `MTP-3 c=8` | `t4h6` | `1,045.18` (`10.899`) | **`1,077.01` (`10.462`)** | **`+3.04%`** (`-4.01%` ms/rd) | `+0 MiB` | **PASS** |
| `PLAIN c=16` | `t4h6` | `1,776.71` (`9.006`) | **`1,841.15` (`8.690`)** | **`+3.63%`** (`-3.51%` ms/rd) | `+0 MiB` | **PASS** |
| `MTP-3 c=16` | `t4h6` | `1,452.26` (`15.409`) | **`1,522.01` (`14.732`)** *(post-fix: `1,535.28`, `+6.35%`)* | **`+4.80%`** (`-4.39%` ms/rd) | `-4 MiB` | **PASS** |
| `MTP-3 c=1` | `t4h4` | `415.60` (`6.055`, `A_det=False`) | **`419.52` (`6.039`)** | **`+0.94%`** (`-0.26%` ms/rd) | `-32 MiB` | **PASS** |
| `PLAIN c=8` | `t4h4` | `1,222.99` (`6.541`) | **`1,310.06` (`6.107`)** *(post-fix: `1,306.37`, `+7.02%`)* | **`+7.12%`** (`-6.65%` ms/rd) | `-32 MiB` | **PASS** |
| `PLAIN c=16` | `t4h4` | `1,869.43` (`8.558`) | **`1,936.91` (`8.261`)** | **`+3.61%`** (`-3.48%` ms/rd) | `+0 MiB` | **PASS** |
| `MTP-3 c=16` | `t4h4` | `1,498.34` (`14.935`) | **`1,567.87` (`14.273`)** | **`+4.64%`** (`-4.43%` ms/rd) | `+4 MiB` | **PASS** |
| `128K` Needle (`8492-ALPHA-9173`) | `t4h6` / `t4h4` | PASS | **PASS** (`361.99` / `375.29 tok/s`) | PASS (exact SHA vs Wave-2) | `0 B` | **PASS** |

- **Honest `t4h6-MTP3-c1` single-prompt `tok/s` disclosure (`*`):** On this single 8K prompt, unifying `T = 1` trunk verify from W4A16 to W4A8 MMA resolved the non-deterministic Wave-2 baseline (`A_det=False`) onto a deterministic continuation with slightly lower single-prompt `tau` (`2.473 -> 2.320`), making single-prompt `tok/s` shift `-3.65%` even while per-round latency improved **`-2.67%`** (`6.013 -> 5.852 ms/rd`). Across the 8-domain evaluation suite, mean `tau` is flat (`2.334 -> 2.337` on `t4h6`), and `t4h4-MTP3-c1` improved both `ms/rd` (`-0.26%`) and `tok/s` (`+0.94%`, `tau 2.516 -> 2.534`).
- **Verification & portability (`c71730144`):** `compute-sanitizer` `memcheck` (`0` errors), `racecheck` (`0` hazards), and `synccheck` (`0` errors) all PASS; `cuda-xray check` (`sm_120a -> sm_121a`) `GO_TO_GPU`, `0/0 B` spills, `VERIFIED_LITMUS_CLEAN`, `PORTABLE`; dual-arch CPU-only `sm_120a` and `sm_121a` builds, `5/5` CPU CTests on both architectures, and `4/4` repo hygiene scripts all PASS.
- **1x DGX Spark (`sm_121a`) status:** Live 1x DGX Spark `sm_121a` verification of Wave-3 (together with unified 5-lane, Wave-2, PR #2 slot parking, Pixtral CUDA vision, and portable test/tool paths) is complete on superseding HEAD `ed2958029` (see the `ed2958029` section above and [`receipts/SPARK2_SM121A_REPORT.md`](receipts/SPARK2_SM121A_REPORT.md): `108.55 tok/s` `t4h6` MTP-3 `c=1`, `71.25 tok/s` Plain `c=1`, `100%` single-SHA warm `c=1` determinism).

---

## Wave-2 Target LM Head & High-Batch Update (Commit `b95c6b305`)

Commit `b95c6b305` on [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) (`nemochonk-nano-95b`, parent `301ef7153`) adds two Blackwell (`sm_120a` / `sm_121a`) optimizations on top of the unified 5-lane release (100% compatible with the published `t4h6` and `t4h4` `.ncto` overlays and lossless MXFP8 pack):

1. **Lossless 2-stage 1-bit coarse-to-fine EXL3 target LM head (`2.24x-3.89x` faster):** packs a `108.0 MiB` 1-bit sign + per-128-col FP16 L1-scale shadow at model load time (`+108..132 MiB` extra VRAM across `c=1..16` and `128K`), screens per-128-row block maxima via Blackwell 256-bit `L1::no_allocate.L2::evict_first.v8.u32` streaming, selects the exact deterministic top-48 blocks per token (`6,144` exact rows/token), and runs bit-identical EXL3 block refinement directly into `d_picks_` inside the trunk CUDA Graph (`100.0%` standalone recall `2,560/2,560`, `0/2,560` Plain greedy mismatches). Automatically bypasses to exact full EXL3 logits for non-greedy sampling, `r.logits != nullptr`, logit bias, `penalty_last_n > 0`, `TP > 1`, or `T > 64`, with lazy exact full-logit fallback in `copy_logits()`.
2. **2.0x faster `c=16` Q8_0 draft screen:** replaces the 61 KiB dynamic-SMEM 1-CTA/SM fallback at `B > 8` with 2-pass static `B <= 8` dispatch (`742-747 -> 370-373 us/rd`, bitwise identical).

### Verified Live 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 600 W, 8K Palindromic ABBA, `kv=16384`, vs `301ef7153`)

Measured on `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (600 W, 96 GB GDDR7, 100% VRAM resident), 4-slot palindromic ABBA (`A1-B1-B2-A2`), warm 8K prompt, `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`, `temperature=0`. All 14 ABBA cells across `c=1..16` (`t4h6` & `t4h4`, Plain & MTP-3) improve (see [`receipts/WAVE2_PRO6000_REPORT.md`](receipts/WAVE2_PRO6000_REPORT.md) for the full 14-cell table):

| Workload | Overlay | Prior (`301ef7153`) tok/s (`ms/rd`) | Wave-2 (`b95c6b305`) tok/s (`ms/rd`) | Delta | Extra VRAM |
|---|---|---:|---:|---:|---:|
| `PLAIN c=1` | `t4h6` | `264.81` (`3.776`) | **`287.71` (`3.476`)** | **`+8.65%`** (`-7.96%` ms/rd) | `+112 MiB` |
| `MTP-3 c=1` | `t4h6` | `388.36` (`6.290`) | **`407.03` (`6.078`)** | **`+4.81%`** (`-3.37%` ms/rd) | `+112 MiB` |
| `MTP-3 c=16` | `t4h6` | `1,368.76` (`16.349`) | **`1,440.80` (`15.531`)** | **`+5.26%`** (`-5.00%` ms/rd) | `+120 MiB` |
| `PLAIN c=1` | `t4h4` | `274.15` (`3.647`) | **`287.29` (`3.481`)** | **`+4.79%`** (`-4.58%` ms/rd) | `+112 MiB` |
| `MTP-3 c=1` | `t4h4` | `407.65` (`6.361`) | **`407.91` (`6.036`)** | **`-5.12%` ms/rd** (`+0.06%` tok/s)* | `+110 MiB` |
| `PLAIN c=16` | `t4h4` | `1,829.84` (`8.744`) | **`1,868.07` (`8.565`)** | **`+2.09%`** (`-2.05%` ms/rd) | `+116 MiB` |
| `MTP-3 c=16` | `t4h4` | `1,424.83` (`15.706`) | **`1,495.30` (`14.965`)** | **`+4.95%`** (`-4.71%` ms/rd) | `+132 MiB` |
| `128K` Needle (`8492-ALPHA-9173`) | `t4h6` / `t4h4` | `239.76` / `329.67 tok/s` | **PASS** (`360.63` / `340.18 tok/s`) | PASS (`t4h4` exact SHA) | `+108 MiB` |

- **Exactness, known `c=1` MTP-3 note, and portability (`b95c6b305`):** Standalone 2-stage recall is `100.0%` (`2,560/2,560`, worst true block rank `23/2048` on `t4h6`, `17/2048` on `t4h4`), Plain greedy parity is `0/2,560` mismatches across 8 domains, and all 12 Plain and batched ABBA cells matched `A1 == B1 == B2 == A2` SHAs 100%. *Known pre-existing note:* `c=1` MTP-3 greedy decode exhibits pre-existing self-nondeterminism on `301ef7153` (`174/1,280` self-mismatches across consecutive `t4h6` MTP-3 runs), which shifted `tau` (`2.591 -> 2.462`) on `t4h4` MTP-3 `c=1` even as step latency dropped `-5.12%` `ms/rd`. Dual-arch CPU-only `sm_120a` and `sm_121a` builds, `5/5` CPU CTests on both architectures, `4/4` repo hygiene scripts, and `cuda-xray` `sm_120a -> sm_121a` static portability (`0/0 B` spills) all passed.
- **1x DGX Spark (`sm_121a`) status:** Live 1x DGX Spark `sm_121a` verification of Wave-2's 2-stage 1-bit LM head screen is complete on superseding HEAD `ed2958029` ([`receipts/SPARK2_SM121A_REPORT.md`](receipts/SPARK2_SM121A_REPORT.md)), where `t4h6` Plain `c=1` matches `t4h4` (`71.25` vs `71.20 tok/s`).

---

## Unified 5-Lane Blackwell Optimization Update (Commit `301ef7153`)

Commit `301ef7153` on [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) (`nemochonk-nano-95b`, parent `35e0a5594`) unifies five orthogonal Blackwell kernel and runtime optimization lanes (100% compatible with the published `t4h6` and `t4h4` `.ncto` overlays and lossless MXFP8 pack):

1. **EXL3 prep fusion and 8-warp GEMM:** single-kernel DRAM-overlapped fused input FWHT128 + `suh` prep (`T=1..32`), 8-warp 1-band/warp GEMM, divisor-balanced deterministic ticketed Split-K, and FP16x2 SIMD `K2=8` BF16 prefill dequantizer.
2. **Blackwell PDL MXFP4 MoE pipeline:** Programmatic Dependent Launch overlap across `W1`, `W2`, and reduction, unified 17.4 KiB 2-half `W2` stage across `T<=8` and `T=9..16` (`0.00e+00` batch-width invariance), and PDL-chained deterministic pair reduction + Latent RMSNorm.
3. **Warp-pair FWHT128 and `K2=12` prefetch:** zero-barrier single-warp paired FWHT128 epilogue, fused `T=2..16` EXL3 `K2=8` with PDL overlap, and software-pipelined 4-warp `K2=12` LM head prefetch.
4. **Wide-GPU MTP-3 and sampling:** `131,072` wide-GPU draft screening vocabulary cap (target verification stays exact over all `262,144` tokens), tuned wide-GPU MTP-3 confidence gates (compact-GPU thresholds preserved), `T<=8` batched verify depth cap with uniform-width CUDA Graph padding, and 32-way split-vocab `float4` deterministic argmax.
5. **Non-weight decode fusions and graphed MTP KV advance:** single-launch GDP rank-3 decode megakernel (solo and batch), fused 528B DSA KV + indexer prep with strided QKV, 1-pass `float4` 11-bit radix TopK, compact-GPU `s48` MQA split, 384-thread `D=3072` norms, 1-pass `float4` online softmax, and CUDA-graphed `advance_mtp_kv_target`.

### Verified Live 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 600 W, 100% VRAM Resident, 8K Paired Palindromic ABBA vs `35e0a5594`)

Measured on `NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (600 W, 96 GB GDDR7, `512/512` experts/layer resident), 4-slot palindromic ABBA (`A1-B1-B2-A2`), warm 8K context, 400 generated tokens, `--no-prefix-cache --prompt-cache 0 --max-context 16384 --no-mtp-adaptive`, `temperature=0`.

| Workload | Overlay | Metric | Prior (`35e0a5594`) | Unified (`301ef7153`) | Delta |
|---|---|---|---:|---:|---:|
| `PLAIN c=1` | `t4h6` | Decode tok/s (`ms/rd`) | `226.20` (`4.421`) | **`265.49` (`3.767`)** | **`+17.37%`** |
| `PLAIN c=1` | `t4h4` | Decode tok/s (`ms/rd`) | `231.72` (`4.315`) | **`275.40` (`3.631`)** | **`+18.85%`** |
| `MTP-3 c=1` (prose) | `t4h6` | Decode tok/s (`ms/rd`) | `295.52` (`7.221`) | **`347.65` (`6.077`)** | **`+17.64%`** (`+18.83%` pass/s) |
| `MTP-3 c=1` (prose) | `t4h4` | Decode tok/s (`ms/rd`) | `308.39` (`7.220`) | **`363.22` (`5.913`)** | **`+17.78%`** (`+22.10%` pass/s) |
| `MTP-3 c=1` (code, `--suffix-draft 0`) | `t4h6` | Decode tok/s (`ms/rd`) | `295.02` (`7.066`) | **`377.94` (`5.927`)** | **`+28.11%`** (`+19.24%` pass/s) |
| `MTP-3 c=1` (JSON, `--suffix-draft 0`) | `t4h6` | Decode tok/s (`ms/rd`) | `361.94` (`7.915`) | **`441.94` (`6.690`)** | **`+22.10%`** (`+18.32%` pass/s) |
| `c=4 PLAIN` | `t4h6` | Pure (`slot3`) / Wall (`slot0`) | `548.05` / `387.11` | **`672.79` / `447.69`** | **`+22.76%`** / **`+15.65%`** |
| `c=4 MTP-3` (prose) | `t4h6` | Pure (`slot3`) / Wall (`slot0`) | `581.95` / `387.46` | **`761.19` / `466.34`** | **`+30.80%`** (3-slot floor `751.70`, `+29.17%`) / **`+20.36%`** |
| `c=4 MTP-3` (mixed) | `t4h6` | Pure (`slot3`) / Wall (`slot0`) | `536.40` / `329.44` | **`738.92` / `400.48`** | **`+37.75%`** / **`+21.56%`** |
| `128K` Needle (`8492-ALPHA-9173`) | `t4h6` | Exact Retrieval | - | **PASS** (`16,061.5 pp/s`, `262.30 tok/s` dec) | PASS |
| `128K` Needle (`8492-ALPHA-9173`) | `t4h4` | Exact Retrieval | - | **PASS** (`16,039.5 pp/s`, `341.15 tok/s` dec) | PASS |

- **Quality, determinism, and portability (`301ef7153`):** `262,144`-way E2E `KL = 3.492e-09` vs prior lane (`KL = 1.567e-07` vs resident BF16 reference, `top1 = 34`, `MTP = [1073, 2731, 14852]`, `verify+rollback = 4/4`); `25/25` `cuda-xray` `sm_120a -> sm_121a` checks `0/0 B` spills `PORTABLE`; `5/5` CPU CTests; `4/4` repo hygiene checks; CPU-only `sm_120a` and `sm_121a` compilation verified.
- **Honest greedy SHA disclosure:** `PLAIN c=1` on `301ef7153` is 12/12 deterministic across warm runs, while exhibiting an expected deterministic FP32 reduction-tree shift on greedy 400-token SHA relative to `35e0a5594` due to the vectorized 384-thread norms and GDP megakernel (`262,144`-way `KL = 3.492e-09` vs prior lane, `KL = 1.567e-07` vs BF16 reference).
- **1x DGX Spark (`sm_121a`) status:** Live 1x DGX Spark `sm_121a` verification of the unified 5-lane optimizations is complete on superseding HEAD `ed2958029` (see the `ed2958029` section above and [`receipts/SPARK2_SM121A_REPORT.md`](receipts/SPARK2_SM121A_REPORT.md)); historical `35e0a5594` overlay launch baselines remain preserved below.

---

## Calibrated EXL3 Trunk & Head Overlays (`--trunk-overlay`, Measured on Commit `35e0a5594`)

Inspired by **[@0xBakeer](https://x.com/0xBakeer)**'s 4-bit trunk bandwidth breakdown and `48.9 tok/s` single-Spark plain decode projection, our calibrated EXL3 `.ncto` overlays quantize all 200 active dense trunk + 7 MTP projections to 4.0 bpw EXL3 (`mul1` codebook, calibrated with exact FP32 Hessians `H = X^T X` over 524,288 disjoint tokens) while keeping sensitive small projections (`gdp_db`, `idx_wq_b`, `idx_wk`, BF16 MoE routers) and all MXFP4 routed experts lossless. Optional 6.0 bpw or 4.0 bpw EXL3 `lm_head` variants further cut per-token traffic.

### Live 1x DGX Spark GB10 (`sm_121a`, 128 GB UMA, 273 GB/s LPDDR5X, Measured on `35e0a5594`)

Measured in paired ABBA order on warm 8,192-token prompts, 400 generated tokens, `--no-prefix-cache --prompt-cache 0`, `temperature=0`, 100% resident.

| Configuration | Active Bytes / tok | **MTP-3 `c=1` (8K)** | MTP-3 Pass Rate | **Plain `c=1` (8K)** | Pure Decode `c=4` (MTP-3 / Plain) | 89K Context (128K Needle `8492-ALPHA-9173`) | 262K-Way KL |
|---|---:|---:|---:|---:|---:|---|---:|
| Lossless MXFP8 (no overlay) | `5.44 GB` | `62.6 tok/s` | `28.9 pass/s` | `38.9 tok/s` | `133.8` / `109.0 tok/s` | PASS (`69.6 tok/s`) | `0.0000` (ref) |
| **4.0 bpw trunk + MXFP8 head** (`1.70 GB`) | `3.59 GB` (`-34.0%`) | **`79.8 tok/s`** (`+27.6%`) | `36.6 pass/s` (`+26.7%`) | **`53.6 tok/s`** (`+37.7%`) | `148.1` / `142.5 tok/s` | PASS (`61.0 tok/s`) | `0.0088` (`98.05%` top-1) |
| **4.0 bpw trunk + 6.0 bpw head** (`2.30 GB`, recommended) | `3.36 GB` (`-38.2%`) | **`81.6 tok/s`** (`+30.4%`) | `38.0 pass/s` (`+31.5%`) | **`56.4 tok/s`** (`+44.9%`) | `149.6` / **`149.9 tok/s`** | PASS (`60.5 tok/s`) | `0.0099` (`98.05%` top-1) |
| **4.0 bpw trunk + 4.0 bpw head** (`2.10 GB`, max speed) | `3.16 GB` (`-41.9%`) | **`81.9 tok/s`** (`+30.8%`) | `39.8 pass/s` (`+37.7%`) | **`59.3 tok/s`** (`+52.2%`) | **`155.9`** / `143.2 tok/s` | PASS (**`94.8 tok/s`**) | `0.0124` (`95.70%` top-1) |

All three overlays beat `@0xBakeer`'s `48.9 tok/s` single-Spark plain target live (`+9.6%`, `+15.3%`, `+21.2%`) and achieve `100.00%` top-5 inclusion (both directions) across 8 held-out multi-domain prompts plus exact 128K needle retrieval on token 1.

**Honest GB10 fixed-overhead catch:** Weight-reduction marginal bandwidth on GB10 reached **`234-263 GB/s` (`86%-96%` of 273 GB/s LPDDR5X peak)**, yet absolute plain speeds landed `~12%-19%` below naive `0.80-0.85 * 273 / active_GB` estimates because of Amdahl's Law: GB10 has **`~3.7 ms/tok` of fixed non-weight latency** (`~2.6 ms/tok` non-weight kernels such as DSA indexer, wide residual, GDP conv1d/rank3, router, norms, and CUDA graph launch + `~1.1 ms/tok` for 201 EXL3 `prep`/Split-K launches). At `3.16 GB / 240 GB/s = 13.17 ms` weight read + `3.70 ms` fixed overhead = `16.87 ms/tok` (`59.3 tok/s`), matching measurement within `0.01 ms`.

### Live 1x NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 96 GB GDDR7, 600 W, Overlay Baseline `35e0a5594`)

| Configuration | Active Bytes / tok | **MTP-3 `c=1` (8K)** | **Plain `c=1` (8K)** | Pure Decode `c=4` (MTP-3 / Plain) | 89K Context (128K Needle) | 262K-Way KL |
|---|---:|---:|---:|---:|---|---:|
| Lossless MXFP8 (no overlay) | `5.44 GB` | `268.8 tok/s` | `201.4 tok/s` | `572.4` / `480.3 tok/s` | PASS | `1.567e-07` |
| **4.0 bpw trunk + MXFP8 head** (`1.70 GB`) | `3.59 GB` (`-34.0%`) | **`287.3 tok/s`** | **`219.5 tok/s`** (`+9.0%`) | **`597.7`** / `535.0 tok/s` | PASS (`220.5 tok/s`) | `0.0088` |
| **4.0 bpw trunk + 6.0 bpw head** (`2.30 GB`, recommended) | `3.36 GB` (`-38.2%`) | **`291.1 tok/s`** | **`225.7 tok/s`** (`+12.0%`) | `583.7` / **`547.6 tok/s`** | PASS (**`289.2 tok/s`**) | `0.0099` |
| **4.0 bpw trunk + 4.0 bpw head** (`2.10 GB`, max speed) | `3.16 GB` (`-41.9%`) | **`304.9 tok/s`** | **`231.5 tok/s`** (`+14.9%`) | - | PASS (`237.0 tok/s`) | `0.0124` |

*(Note: 8K prefill runs `+6.3%-6.6%` longer on GB10 and `+18%` longer on PRO 6000 with an overlay because `T > 32` prefill dequantizes EXL3 to BF16 cuBLAS GEMM instead of native FP8 cuBLASLt; decode gains dominate overall throughput.)*

---

## Step-by-Step Install & Run

### Option 1: Manual Step-by-Step

#### 1. Clone and build Basalt with the `nemochonk` model target

```bash
git clone --branch nemochonk-nano-95b https://github.com/aktor-lab/basalt.git && cd basalt
git rev-parse --short=9 HEAD    # db8d96244 (6 serving/grammar/vision/health fixes on top of ed2958029, 3cd95383e Pixtral CUDA vision, and c71730144 Wave-3)

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nemochonk -DBUILD_TESTING=ON
cmake --build build             # writes ./bin/basalt
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # server dependencies
```

The CUDA architecture is picked automatically: `sm_120a` on x86-64 and `sm_121a` on Arm64 (DGX Spark). The same branch and commit are used on both.

#### 2. Download the `.basalt` pack (`61.92 GB`) and optional `.ncto` overlay (`1.70-2.30 GB`)

**Path A: Download pre-packed weights + recommended calibrated overlay from Hugging Face:**

```bash
mkdir -p ./weights
# Required lossless base pack (61.92 GB)
hf download aktor-lab/NemoChonk-Nano-95B-A7B-Basalt NemoChonk-Nano-95B-A7B-Preview.basalt --local-dir ./weights

# Optional calibrated EXL3 overlay (pick one; 4.0 trunk + 6.0 head recommended)
hf download aktor-lab/NemoChonk-Nano-95B-A7B-Basalt nemochonk_trunk_4.0bpw_head_6.0bpw.ncto --local-dir ./weights

# Verify SHA-256 checksums
printf '%s\n' \
  "7588a5375e0783a0f781ad0c5420c9f14c2156c8bb26ce5c449882dd6753ebe5  ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt" \
  "b2170234e54cf60b9c4bea557472296ad97e44eff5c23a1bf617c7ebcb8eebca  ./weights/nemochonk_trunk_4.0bpw_head_6.0bpw.ncto" \
  | sha256sum -c -
```

All overlay SHA-256 checksums on [`aktor-lab/NemoChonk-Nano-95B-A7B-Basalt`](https://huggingface.co/aktor-lab/NemoChonk-Nano-95B-A7B-Basalt):

| File | Bytes | SHA-256 |
|---|---:|---|
| `nemochonk_trunk_exl3_4.0bpw.ncto` | `1,699,053,888` | `c659bd3ca390f64f0adc88deea6b5265b8f94ff2096732a45161ec93efbf0cf1` |
| `nemochonk_trunk_4.0bpw_head_6.0bpw.ncto` | `2,303,564,288` | `b2170234e54cf60b9c4bea557472296ad97e44eff5c23a1bf617c7ebcb8eebca` |
| `nemochonk_trunk_4.0bpw_head_4.0bpw.ncto` | `2,102,237,696` | `c1e0ab86e4751b5d112837cfb2f3559a8899089ac9eedb3022cfe1006b52c985` |
| `quant_summary.json` | `11,551` | `c613638bdd1d317a0114d83f0e5c362e5f14b741c35892f84224d19ab3b4d1a2` |

**Path B: Convert the base `.basalt` pack locally from Mistral's official Hugging Face checkpoint** *(bit-exact nibble repack, zero re-quantization loss)*:

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./checkpoints/NemoChonk-Nano-95B-A7B-Preview
python3 tools/convert/convert.py \
  --checkpoint ./checkpoints/NemoChonk-Nano-95B-A7B-Preview \
  --out ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt
```

#### 3. Start the local OpenAI-compatible server

> [!NOTE]
> **Context length (`--max-context`):** If omitted, Basalt defaults to **`--max-context 8192`**. All commands below pass `--max-context 65536` (also live-verified at `--max-context 131072` on DGX Spark GB10 at `62.88 GiB` used with `--vision dynamic`; adjust up to `1048576` depending on available memory).
>
> **Readiness (`/health`):** Poll `GET /health` before sending traffic. It returns HTTP **`503 Service Unavailable`** with `{"status": "loading", "loaded": false}` while weights load, and HTTP **`200 OK`** with `{"status": "ok", "loaded": true}` once ready.

**DGX Spark GB10 128 GB or RTX PRO 6000 96 GB with calibrated EXL3 overlay (100% resident, MTP-3 enabled):**

```bash
./bin/basalt serve ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt \
  --trunk-overlay ./weights/nemochonk_trunk_4.0bpw_head_6.0bpw.ncto \
  --max-context 65536 \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --draft-lm-head q80-screen --pack-mxfp8-on-load
```

**Lossless MXFP8 mode (omit `--trunk-overlay`):**

```bash
./bin/basalt serve ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt \
  --max-context 65536 \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --draft-lm-head q80-screen --pack-mxfp8-on-load
```

**In-engine Pixtral CUDA vision (`--vision dynamic`, reads `vision/pixtral` directly from the existing `61.92 GB` pack; automatic single-copy unified memory on integrated GPUs like GB10 without needing `--resident-budget-gib`, and `0 MiB` idle VRAM overhead after `images_done()`):**

```bash
./bin/basalt serve ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt --vision dynamic \
  --trunk-overlay ./weights/nemochonk_trunk_4.0bpw_head_6.0bpw.ncto \
  --max-context 65536 \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --draft-lm-head q80-screen --pack-mxfp8-on-load
```

**32 GB VRAM (async CPU expert offload + adaptive MTP-3; verified only under a simulated 32 GB cap on the PRO 6000; add `--vision dynamic` for dynamic expert-lent vision, `31,138 MiB` peak in simulated 32 GB test):**

```bash
./bin/basalt serve ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt \
  --max-context 65536 \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --mtp-adaptive --draft-lm-head q80-screen --pack-mxfp8-on-load \
  --shortcut-moe-overlap
```

*(Optional: raise `--max-context 131072` for 128K context, add `--mtp-depth 0` for plain non-speculative decode, add `--no-grammar` to disable grammar on all requests including `strict: true` tools while returning HTTP 400 on JSON structured `response_format`, or add `--deterministic-parity` to pin draft window sizing and disable wall-clock cost learning. Recommended chat sampling defaults: `temperature=1.0`, `top_p=1.0`, `min_p=0.005`. Vision status: `--vision off` (omitting `--vision`) remains the default text-only mode; pass `--vision dynamic` on commit `db8d96244` to enable full in-engine Pixtral CUDA vision using all 276 bundled BF16 weights (`3.11 GiB` / `3.34 GB`) in `vision/pixtral` with zero pack re-download.)*

#### 4. Verify the server responds

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NemoChonk-Nano-95B-A7B-Preview",
    "messages": [{"role": "user", "content": "Write a 3-line haiku about local GPUs."}],
    "temperature": 0,
    "max_tokens": 64
  }'
```

The CPU unit tests (`nemochonk_overlay_test`, `nemochonk_pack_test`, `nemochonk_tp2_math_test`) are built into `build/` and runnable via `ctest --test-dir build --output-on-failure`.

### Option 2: Install with Your Coding Agent (Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode**:

```text
Clone https://github.com/aktor-lab/NemoChonk-95B-Basalt.git, read README.md and ENGINE_PIN.json, build Basalt at commit db8d96244 (branch nemochonk-nano-95b; 6 serving/grammar/vision/health fixes on top of ed2958029, 3cd95383e Pixtral CUDA vision, and c71730144 Wave-3) with -DBASALT_MODELS=nemochonk -DBUILD_TESTING=ON, download NemoChonk-Nano-95B-A7B-Preview.basalt and nemochonk_trunk_4.0bpw_head_6.0bpw.ncto from aktor-lab/NemoChonk-Nano-95B-A7B-Basalt, verify both SHA-256 checksums, then start ./bin/basalt serve on http://127.0.0.1:8080/v1 with --max-context 65536 --trunk-overlay (and --vision dynamic if multimodal is needed) and the right flags for my GPU.
```

### Check your speed

*Optional.* With the server running, this measures your own machine in 1-2 minutes and writes a card you can keep or share. It runs locally and uploads nothing.

Run it in a clone of this repo that sits next to your `basalt` folder:

```bash
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.7 aktor-verify \
  --url http://127.0.0.1:8080/v1 --recipe ./aktor.json \
  --weights ../basalt/weights/NemoChonk-Nano-95B-A7B-Preview.basalt \
  --engine-version "$(git -C ../basalt rev-parse --short=9 HEAD)" --yes
```

<img src="https://raw.githubusercontent.com/aktor-lab/aktor-verify/v0.1.7/docs/sample-card.png" alt="Sample card" width="300">

*Sample card, to show the layout. More: [aktor-verify](https://github.com/aktor-lab/aktor-verify).*

---

## Hardware Tiers & Lossless Baseline Receipts

All runs measured on **warm 8,192-token prompts**, `temperature=0`, `--no-prefix-cache --prompt-cache 0`, **median of 3 warm runs** after 1 warmup.

| Hardware Tier | Placement | MTP-3 `c=1` | Plain `c=1` | 8K Prompt Wait (TTFT) | Batched Agg (MTP-3 / Plain) | Pin |
|---|---|---:|---:|---:|---:|---|
| **RTX PRO 6000 96 GB** (Wave-3 determinism + batched DSA + overlays, 600 W) | 100% resident | **`419.5 tok/s`** (`t4h4`; `396.4` `t4h6`, `-2.67%` ms/rd, `0/1,280` det) | **`287.7 tok/s`** (`t4h4`; `286.3` `t4h6`, `0/2,560` Plain) | `0.40 s` (`128K` needle PASS: `362.0`/`375.3 tok/s`) | `c=16`: **`1,567.9`** / **`1,936.9 tok/s`** (`t4h4`); `1,535.3` / `1,841.2` (`t4h6`) | **`c71730144`** |
| **DGX Spark GB10 128 GB** (live `sm_121a` verified HEAD + calibrated EXL3 overlays) | 100% resident | **`108.55 tok/s`** (`t4h6` prose, `tau=2.494`; `96.62` `t4h4`, `117.02` JSON, `85.91` code; 100% single-SHA) | **`71.25 tok/s`** (`t4h6`; `71.20` `t4h4`) | `1.59 s` (`5,155 pp/s`; `128K` needle PASS `118.08`/`116.73 tok/s`, `4,330.6 pp/s`) | `c=4` (`t4h6`): **`169.74`** pure (`119.50` wall) / **`175.59`** pure (`114.96` wall); mixed `149.15` / `98.03` | **`ed2958029`** |
| **RTX PRO 6000 96 GB** (Wave-2 + calibrated EXL3 overlay, 600 W) | 100% resident | `407.0 tok/s` (`t4h6`; `407.9` `t4h4`, `-5.12%` ms/rd) | `287.7 tok/s` (`t4h6`; `287.3` `t4h4`) | `0.40 s` (`128K` needle PASS) | `c=16`: `1,495.3` / `1,868.1 tok/s` (`t4h4`); `1,440.8` / `1,776.1` (`t4h6`) | `b95c6b305` |
| **RTX PRO 6000 96 GB** (unified 5-lane + calibrated EXL3 overlay, 600 W) | 100% resident | `363.2 tok/s` (`t4h4` prose; `441.9` JSON, `377.9` code `t4h6`) | `275.4 tok/s` (`t4h4`; `265.5` `t4h6`) | `0.40 s` (`16,062 pp/s` at 128K) | `c=4`: `761.2` (3-slot floor `751.7`) / `672.8 tok/s` (`t4h6`) | `301ef7153` |
| **DGX Spark GB10 128 GB** (calibrated EXL3 overlay, prior baseline) | 100% resident | `81.9 tok/s` (`94.8` at 89K) | `59.3 tok/s` | `1.89 s` (`4,325 pp/s`) | `c=4`: `155.9` / `149.9 tok/s` | `35e0a5594` |
| **RTX PRO 6000 96 GB** (calibrated EXL3 overlay baseline, 600 W) | 100% resident | `304.9 tok/s` | `231.5 tok/s` | `0.41 s` (`20,170 pp/s`) | `c=4`: `597.7` / `547.6 tok/s` | `35e0a5594` |
| **DGX Spark GB10 128 GB** (lossless unified upgrade) | 100% resident (`62.9 GiB` free UMA) | **`77.0 tok/s`** | **`42.5 tok/s`** | **`1.29 s`** (`6,341 pp/s`, **`2.80x`** vs `3.62 s`) | `c=16`*: `287.9` / **`313.0 tok/s`** | `30cfd50d8` |
| **RTX PRO 6000 96 GB** (lossless MXFP8, 600 W) | 100% resident | `268.8 tok/s` (`236.0` on `0ec719ed9`) | `201.4 tok/s` (`163.6` on `0ec719ed9`) | **`0.34 s`** (`23,794 pp/s`) | `c=4`: `572.4` / `480.3 tok/s` | `35e0a5594` |
| **Simulated 32 GB Cap** *(caveat below)* | Offload (`87-89%` VRAM hits) | `152.2 tok/s` (adaptive) | `129.6 tok/s` | `7.81 s` | - | `0ec719ed9` |
| **DGX Spark GB10 128 GB** (initial launch baseline) | 100% resident (`5.64 s` load) | `53.4 tok/s` | `33.6 tok/s` | `3.62 s` (`2,260 pp/s`) | `c=4`: `117.5` / `96.1 tok/s` | `e4cffd88c` |

*\*Note: `c=16` batched aggregate (`313.0` plain / `287.9` MTP-3) and `256K` 0-OOM numbers were measured on the source DGX Spark upgrade branches unified into `30cfd50d8`.*

### Highlights & Honest Caveats

- **Exactness & backward compatibility (`35e0a5594`):** Omitting `--trunk-overlay` leaves lossless MXFP8 execution untouched (`262,144`-way `KL = 1.567e-07`, `top1 = 34` exact, MTP `3/3` exact, verify+rollback `4/4`). All 17 dense EXL3 CUDA kernel entries compile with `0/0 B` local-memory spills and verified `sm_120a` + `sm_121a` portability (`0.00e+00` batch-width invariance across `T = 1, 4, 8, 16, 20`).
- **Determinism status (honest disclosure):** On unified `30cfd50d8` / `35e0a5594`, plain greedy decode is bit-exact within process (`1/3` across 200 tokens at 8K even without `--deterministic-parity`, and `6/6` cross-process bit-exact under `--deterministic-parity`). Warm `--deterministic-parity` 8K MTP-3 matched across runs (`1/3` on first run and `2/2` warm reps on second run), while one cold-capture `rep0` differed on a single tie token at token 41; full cold-to-warm MTP-3 capture parity remains tracked as a follow-up.
- **Long context verified:** `128K` needle (`8492-ALPHA-9173` in 89,337-token prompt) passed exact across lossless MXFP8 and calibrated EXL3 overlays on both DGX Spark GB10 (up to `118.08 tok/s` `t4h6` / `116.73 tok/s` `t4h4` at `4,330.6 pp/s` on `ed2958029`; `94.8 tok/s` prior baseline on `35e0a5594`) and RTX PRO 6000 (up to `375.29 tok/s` on `c71730144`, `289.2 tok/s` on `35e0a5594`). `256K` 0-OOM execution verified on DGX Spark GB10 (`61.7 GiB` free UMA plain / `59.2 GiB` MTP-3) and `256K` exact needle on RTX PRO 6000 (`194.3 tok/s`, `38.8 GiB` free VRAM).
- **32 GB VRAM caveat (honest disclosure):** The `129.6 / 152.2 tok/s` 32 GB numbers were measured via **simulated VRAM cap** (`--vram-reserve-mib 65536`) on an RTX PRO 6000 (Gen5 PCIe host bandwidth), **not** yet on a physical RTX 5090 32 GB or RTX PRO 4500 32 GB.

---

## Troubleshooting

- **Only 8192 context available:** Basalt defaults to `--max-context 8192` when `--max-context` is omitted. Pass `--max-context 65536` or `--max-context 131072` (up to `1048576` depending on available memory).
- **Readiness probe during model load:** `GET /health` returns HTTP `503 Service Unavailable` with `{"status": "loading", "loaded": false}` until model loading completes, then HTTP `200 OK` with `{"status": "ok", "loaded": true}`.
- **Disabling grammar (`--no-grammar`):** Passing `--no-grammar` disables grammar on all requests (including `strict: true` tools) and returns HTTP `400` for JSON structured `response_format` (`json_schema` / `json_object`) stating grammar is disabled via `--no-grammar`.
- **Out of VRAM on 32 GB cards:** Ensure `--shortcut-moe-overlap` and `--mtp-adaptive` are set.
- **Vision (`--vision`) flags:** Use `--vision dynamic` (on commit `db8d96244`, building on `ed2958029` and `3cd95383e`) to enable in-engine Pixtral CUDA vision directly from the bundled `vision/pixtral` section (`276` BF16 tensors, `3.11 GiB` / `3.34 GB`, zero pack re-download, `0 MiB` idle VRAM overhead after `images_done()`). On integrated unified-memory GPUs like DGX Spark GB10 (`cudaDevAttrIntegrated != 0`), `--vision dynamic` automatically keeps one single expert copy (~73-76 GiB peak vs ~107 GiB before) unless `--resident-budget-gib` is explicitly passed; discrete GPUs keep separate host-RAM/VRAM expert lending. Omitting `--vision` (`--vision off`) stays in default text-only mode; `--vision-external` / `--vision cpu` / `--vision 0` are refused because NemoChonk vision executes in-engine.
- **Slow first token on cold start:** Model load + on-load planar MXFP8 repack takes `~5.3-5.6 s` from fast NVMe; subsequent requests stay warm.
- **CUDA arch mismatch:** Verify `nvcc --version` is **CUDA 13.0+** and your GPU is Blackwell (`sm_120` / `sm_121`).

---

## License & Credits

- **Recipes, scripts, and receipts:** Licensed under **MIT** (see [`LICENSE`](LICENSE)).
- **Model weights and overlays:** Base model [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), derivative `.basalt` pack weights, and derivative `.ncto` overlays are governed by the **Mistral 5 Ecosystem Open-Weight License** (modified MIT; requires retaining attribution `2026 - Mistral` and this notice; commercial license from Mistral required for Model-as-a-Service providers or organizations with >$1B annual revenue). See [`NOTICE`](NOTICE).
- **Community credit:** Thank you to **[@0xBakeer](https://x.com/0xBakeer)** for the 4-bit trunk bandwidth math and single-Spark target that motivated the calibrated EXL3 overlay work, to **MushroomMan321** for PR #2 (`90126bfb1` / `f42ff9e81` / `2e5e841cb`: conversation parking and solo-slot reuse, included in `ed2958029`), and to Turboderp's ExLlamaV3 (`MIT`) for the `mul1` trellis codebook and LDLQ quantizer.
- **Equal Co-Authors:** **Lasse ([`@lasse_ai`](https://x.com/lasse_ai))** & **Niklas Lenz ([`@niklaslenz_ai`](https://x.com/niklaslenz_ai))** under **[@AktorLab](https://x.com/AktorLab)**.

---

## For Coding Agents & Automation

- **Machine-readable manifests:** [`ENGINE_PIN.json`](ENGINE_PIN.json) | [`aktor.json`](aktor.json) | [`receipts/README.md`](receipts/README.md)
- **Pinned engine:** [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) branch `nemochonk-nano-95b` at `db8d96244` (6 serving/grammar/vision/health fixes verified live on 1x GB10 on top of `ed2958029` portable test/tool paths + full GB10 ABBA receipts, `3cd95383e` Pixtral CUDA vision, PR #2 conversation parking by MushroomMan321, and `c71730144` Wave-3; RTX PRO 6000 `sm_120a` Wave-3/5-lane speed receipts remain attributed to `c71730144` / `301ef7153` in `ENGINE_PIN.json`).
- **Verification contract:** after `/health` returns HTTP `200` (`loaded: true`) and `/v1/models` answers, run the `aktor-verify` command from *Check your speed* (pinned `@v0.1.7`). Exit `0` pass · `2` sanity check failed · `1` tool error; `aktor.json` has no expected range yet, so exit `3` does not occur. Never edit `receipt.json` afterwards.

| Tier | Engine branch | Commit | CUDA Arch | Verification Status |
|---|---|---|---|---|
| RTX PRO 6000 96 GB (Wave-3 + Wave-2 + unified 5-lane + overlays + lossless) | `nemochonk-nano-95b` | `c71730144` (Wave-3 receipts) / `db8d96244` (HEAD) | `sm_120a` | Live paired palindromic ABBA 8K plain/MTP-3 across `c=1..16` (`t4h6` & `t4h4`), `0/1,280` MTP-3 `c=1` & `0` batched `c=4/8/16` self-mismatches, `0/2,560` Plain greedy mismatches vs `301ef7153`, `B1==B2` on `14/14` ABBA cells, 128K needle PASS (`361.99`/`375.29 tok/s`), `compute-sanitizer` `memcheck`/`racecheck`/`synccheck` (`0` errors / `0` hazards), `cuda-xray` `0/0 B` spills, `96/96` x86_64 CPU CTests on `db8d96244`, and repo hygiene verified |
| DGX Spark GB10 128 GB (HEAD + 6 serving/grammar/vision/health fixes + Wave-3/2 + 5-lane + PR #2 + vision + overlays) | `nemochonk-nano-95b` | `db8d96244` (live) / `ed2958029` (8K ABBA receipts) | `sm_121a` | Live GB10 verification of all 6 fixes on `db8d96244` (tool calls HTTP 200, concurrent `json_schema` + `tools` + forced `resample_row()` + error isolation, `--no-grammar` covering `strict: true` tools + HTTP 400 on JSON formats, `--vision dynamic` single-copy UMA `73.05`/`76.46 GiB` vs `107.32 GiB` before and `62.88 GiB` at `131072` context, `/health` 503->200, `81/81` Python tests + ARM64 CTests PASS); paired 8K ABBA receipts on parent `ed2958029` (`108.55` `t4h6` / `96.62` `t4h4` MTP-3 `c=1`, `71.25` / `71.20` Plain `c=1`, `128K` needle PASS, `7/7` E2E parity PASS) |
| Simulated 32 GB cap | `nemochonk-nano-95b` | `db8d96244` (receipts on ancestor `0ec719ed9`; vision lending `31,138 MiB` peak on `3cd95383e`) | `sm_120` | `0ec719ed9` hardware-verified offload; `3cd95383e` simulated 32 GB dynamic vision lending verified; lossless path and discrete-GPU lending preserved |

- **Benchmark hygiene flags:** Always pass `--no-prefix-cache --prompt-cache 0` and `temperature=0` for reproducible warm 8K measurements, and disclose whether 32 GB results are physical hardware or `--vram-reserve-mib 65536` simulation.
