<div align="center">
  <img src="assets/preview-banner.png" alt="Mistral NemoChonk-Nano-95B on Basalt — Lasse (@lasse_ai) & Niklas Lenz (@niklaslenz_ai)" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab/NemoChonk-Nano-95B-A7B-Basalt"><img src="https://img.shields.io/badge/Hugging_Face-Basalt_Pack-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Basalt Pack" /></a>
  <a href="https://x.com/AktorLab"><img src="https://img.shields.io/badge/@AktorLab-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@AktorLab" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

# NemoChonk-Nano-95B on Basalt

**Equal Collaborators:** **Lasse ([`@lasse_ai`](https://x.com/lasse_ai))** & **Niklas Lenz ([`@niklaslenz_ai`](https://x.com/niklaslenz_ai))**

Run Mistral AI's **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (95B total / 7B active MoE, 1M max context, built-in MTP3 drafter, Pixtral vision) locally on **NVIDIA Blackwell (`sm_120` / `sm_121`)** — verified on a single **RTX PRO 6000 96 GB** and **DGX Spark GB10 128 GB**, plus a **simulated 32 GB VRAM cap** using async CPU expert offload.

Ships as a **single `.basalt` pack** (`NemoChonk-Nano-95B-A7B-Preview.basalt`, `61.92 GB`, bit-exact MXFP4 routed experts + planar MXFP8 linear projections + bundled `tekken.json` v15 tokenizer & sequential MoE MTP3 drafter) with unified `sm_120` + `sm_121a` Blackwell kernels and `3.23e-7` full-vocab KL vs BF16/reference logits.

> [!IMPORTANT]
> **Hardware & Prerequisites:** Requires **NVIDIA Blackwell (`sm_120` / `sm_121`)**, **CUDA 13.0+**, **CMake 3.24+**, **Ninja**, **GCC 13+**, **Python 3.10+**, and **>= 65 GB free disk** (for the `61.92 GB` pack; `>= 130 GB` if converting locally from the raw Hugging Face checkpoint). Pre-Blackwell GPUs are unsupported.

---

## Step-by-Step Install & Run

### Option 1 — Manual Step-by-Step

#### 1. Clone and build Basalt with the `nemochonk` model target

```bash
git clone --branch nemochonk-nano-95b https://github.com/aktor-lab/basalt.git && cd basalt
git rev-parse --short=9 HEAD    # must print 0ec719ed9 (unified sm_120 + sm_121a, includes the DGX Spark commits)

cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=nemochonk -DBUILD_TESTING=ON
cmake --build build             # writes ./bin/basalt
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # server dependencies
```

The CUDA architecture is picked automatically: `sm_120` on x86-64 and `sm_121` on Arm64 (DGX Spark). The same branch and commit are used on both.

#### 2. Get the single-file `.basalt` pack (`61.92 GB`)

**Path A — Download the pre-packed `.basalt` file from Hugging Face:**

```bash
mkdir -p ./weights
hf download aktor-lab/NemoChonk-Nano-95B-A7B-Basalt NemoChonk-Nano-95B-A7B-Preview.basalt --local-dir ./weights
echo "7588a5375e0783a0f781ad0c5420c9f14c2156c8bb26ce5c449882dd6753ebe5  ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt" | sha256sum -c -
```

**Path B — Convert locally from Mistral's official Hugging Face checkpoint** *(bit-exact nibble repack, zero re-quantization loss)*:

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./checkpoints/NemoChonk-Nano-95B-A7B-Preview
python3 tools/convert/convert.py \
  --checkpoint ./checkpoints/NemoChonk-Nano-95B-A7B-Preview \
  --out ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt
```

#### 3. Start the local OpenAI-compatible server

**RTX PRO 6000 96 GB or DGX Spark GB10 128 GB (100% resident in VRAM, MTP3 enabled):**

```bash
./bin/basalt serve ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --draft-lm-head q80-screen --pack-mxfp8-on-load
```

**32 GB VRAM (async CPU expert offload + adaptive MTP3 — verified only under a simulated 32 GB cap on the PRO 6000):**

```bash
./bin/basalt serve ./weights/NemoChonk-Nano-95B-A7B-Preview.basalt \
  --host 127.0.0.1 --port 8080 \
  --mtp-depth 3 --mtp-adaptive --draft-lm-head q80-screen --pack-mxfp8-on-load \
  --shortcut-moe-overlap
```

*(Optional: add `--vision resident|cpu-stage|off` to control Pixtral vision placement, or `--mtp-depth 0` for plain non-speculative decode. Recommended chat sampling defaults: `temperature=1.0`, `top_p=1.0`, `min_p=0.005`.)*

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

The parity test programs (`nemochonk_pack_test`, `nemochonk_cpu_offload_oracle_test`, `nemochonk_e2e_parity_test`) are built into `build/` but default to our internal golden-reference directory, so the chat check above is the simplest way to confirm your install works.

### Option 2 — Install with Your Coding Agent (Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode**:

```text
Clone https://github.com/aktor-lab/NemoChonk-95B-Basalt.git, read README.md and ENGINE_PIN.json, build Basalt with -DBASALT_MODELS=nemochonk -DBUILD_TESTING=ON, download NemoChonk-Nano-95B-A7B-Preview.basalt from aktor-lab/NemoChonk-Nano-95B-A7B-Basalt (or convert from mistralai/NemoChonk-Nano-95B-A7B-Preview), verify the pack SHA-256, then start ./bin/basalt serve on http://127.0.0.1:8080/v1 using the right flags for my GPU.
```

---

## Hardware Tiers & Verified Headline Speeds

All runs measured on **warm 8,192-token prompts**, `400` generated tokens, `temperature=0`, `--no-prefix-cache --prompt-cache 0`, **median of 3 warm runs** after 1 warmup.

| Hardware Tier | Placement | Plain `c=1` | MTP3 `c=1` | 8K Prompt Wait (TTFT) | 4-User Agg (Plain / MTP3) | Pin |
|---|---|---:|---:|---:|---:|---|
| **RTX PRO 6000 96 GB** (`sm_120`, 600 W) | 100% resident | `163.6 tok/s` | **`236.0 tok/s`** (`255.9` C++ code) | **`0.83 s`** (`9,882 pp/s`) | `425.2` / **`520.9 tok/s`** | `0ec719ed9` |
| **Simulated 32 GB Cap** *(caveat below)* | Offload (`87–89%` VRAM hits) | `129.6 tok/s` | **`152.2 tok/s`** (adaptive) | `7.81 s` | — | `0ec719ed9` |
| **DGX Spark GB10 128 GB** (`sm_121a`, Arm64) | 100% resident (`5.64 s` load) | `33.6 tok/s` | **`53.4 tok/s`** | **`3.62 s`** (`2,260 pp/s`) | `96.1` / **`117.5 tok/s`** | `e4cffd88c` |

### Highlights & Honest Caveats

- **Exactness & parity:** Full-vocab 262,144-way `KL = 3.229e-07` vs reference logits (310× below the `1e-4` gate); `3/3` exact MTP3 draft tokens; `4/4` accepted verify+rollback window; `5/5` Tier A kernel oracles passed; `0/0 B` local-memory spills across all modified CUDA kernels (`cuda-xray v0.4.1`).
- **Long context verified:** `128K` (`137.9 tok/s`) and `256K` (`194.3 tok/s`, `38.8 GiB` free VRAM) needle-in-a-haystack retrieval both passed exact on RTX PRO 6000 (Phase 3).
- **32 GB VRAM caveat (honest disclosure):** The `129.6 / 152.2 tok/s` 32 GB numbers were measured via **simulated VRAM cap** (`--vram-reserve-mib 65536`) on an RTX PRO 6000 (Gen5 PCIe host bandwidth), **not** yet on a physical RTX 5090 32 GB or RTX PRO 4500 32 GB. Real 5090 numbers will be published once qualified.
- **DGX Spark prefill speedup:** `3.62 s` 8K TTFT (`2,260 tok/s`) is **15.4× faster** than our initial `55.8 s` GB10 baseline.

---

## Troubleshooting

- **Out of VRAM on 32 GB cards:** Ensure `--shortcut-moe-overlap` and `--mtp-adaptive` are set, and keep `--vision cpu-stage` or `--vision off` if you don't need image inputs.
- **Slow first token on cold start:** Model load + on-load planar MXFP8 repack takes `~5.3–5.6 s` from fast NVMe; subsequent requests stay warm.
- **CUDA arch mismatch:** Verify `nvcc --version` is **CUDA 13.0+** and your GPU is Blackwell (`sm_120` / `sm_121`).

---

## License & Credits

- **Recipes, scripts, and receipts:** Licensed under **MIT** (see [`LICENSE`](LICENSE)).
- **Model weights:** Base model [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and derivative `.basalt` pack weights are governed by the **Mistral 5 Ecosystem Open-Weight License** (modified MIT — requires retaining attribution `2026 - Mistral` and this notice; commercial license from Mistral required for Model-as-a-Service providers or organizations with >$1B annual revenue). See [`NOTICE`](NOTICE).
- **Equal Co-Authors:** **Lasse ([`@lasse_ai`](https://x.com/lasse_ai))** & **Niklas Lenz ([`@niklaslenz_ai`](https://x.com/niklaslenz_ai))** under **[@AktorLab](https://x.com/AktorLab)**.

---

## For Coding Agents & Automation

- **Machine-readable manifests:** [`ENGINE_PIN.json`](ENGINE_PIN.json) · [`aktor.json`](aktor.json) · [`receipts/README.md`](receipts/README.md)
- **Pinned engine:** [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) branch `nemochonk-nano-95b` at `0ec719ed9` for every tier. The DGX Spark numbers were measured on `e4cffd88c`, which is an ancestor of `0ec719ed9`; the unified commit was then verified on the RTX PRO 6000.

| Tier | Engine branch | Commit | CUDA Arch |
|---|---|---|---|
| RTX PRO 6000 96 GB / simulated 32 GB cap | `nemochonk-nano-95b` | `0ec719ed9` | `sm_120` |
| DGX Spark GB10 | `nemochonk-nano-95b` | `0ec719ed9` (Spark runs measured at `e4cffd88c`) | `sm_121` |

- **Benchmark hygiene flags:** Always pass `--no-prefix-cache --prompt-cache 0` and `temperature=0` for reproducible warm 8K measurements, and disclose whether 32 GB results are physical hardware or `--vram-reserve-mib 65536` simulation.
