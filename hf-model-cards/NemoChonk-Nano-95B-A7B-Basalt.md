---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
pipeline_tag: text-generation
tags:
  - mistral
  - nemochonk
  - basalt
  - mxfp4
  - mxfp8
  - mtp
  - moe
  - blackwell
---

# NemoChonk-Nano-95B-A7B-Basalt

**[Recipes, build guide & receipts: aktor-lab/NemoChonk-95B-Basalt](https://github.com/aktor-lab/NemoChonk-95B-Basalt)** · **[All models: huggingface.co/aktor-lab](https://huggingface.co/aktor-lab)**

By **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, equal co-authors. Recipes and model card are MIT; model weights are governed by the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`).

Single-file **Basalt** `.basalt` pack (`NemoChonk-Nano-95B-A7B-Preview.basalt`, `61.92 GB`) for NVIDIA Blackwell GPUs (`sm_120` and `sm_121`), bit-exact repacked from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) with zero re-quantization loss (`262,144`-way full-vocab `KL = 3.229e-07`).

## Artifact Details

| Field | Value |
|---|---|
| File | `NemoChonk-Nano-95B-A7B-Preview.basalt` |
| Size | `61,918,589,327` bytes (`61.92 GB` / `57.67 GiB`) |
| SHA-256 | `7588a5375e0783a0f781ad0c5420c9f14c2156c8bb26ce5c449882dd6753ebe5` |
| Base model | [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral 5 Ecosystem Open-Weight License, `2026 - Mistral`) |
| Target hardware | NVIDIA Blackwell `sm_120` (RTX PRO 6000 96 GB; 32 GB offload simulated via VRAM cap) & `sm_121` (DGX Spark GB10 128 GB) |

## Quick Download

```bash
hf download aktor-lab/NemoChonk-Nano-95B-A7B-Basalt NemoChonk-Nano-95B-A7B-Preview.basalt --local-dir ./weights
```

See **[aktor-lab/NemoChonk-95B-Basalt](https://github.com/aktor-lab/NemoChonk-95B-Basalt)** for full step-by-step build, launch, and verification instructions.
