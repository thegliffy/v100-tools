---
name: gpu-context-fit
description: Use when asked if a GPU fits a model or context size.
---

# GPU Context Fit (LLM VRAM Math)

Answering "can this GPU hold model X / more context?" — always grounded in a
live VRAM probe, never memory of the spec sheet.

## Procedure

1. **Probe VRAM live** — specs drift (cards get sold/upgraded). For a ComfyUI
   host, read the GPU straight off the API:
   ```bash
   curl -s -m 8 http://HOST:8188/system_stats | python3 -m json.tool | grep -A8 '"devices"'
   ```
   `vram_total`/`vram_free` are bytes. If no ComfyUI is up, use `nvidia-smi`
   / `rocm-smi` / `xpu-smi` over SSH, or the known spec with an explicit
   "unverified" caveat.
2. **Usable VRAM ≈ total − 1–2 GB** for OS/display/framebuffer overhead
   (more if another workload like ComfyUI shares the card). **`torch_vram_total`
   is the allocator's cached pool at this moment, NOT a ceiling — it grows
   toward physical VRAM on demand.** Judge fit against `vram_total`; on
   AMD/ROCm hosts cross-check with sysfs
   `/sys/class/drm/card*/device/mem_info_vram_total` before declaring a model
   too big (a user will know their card's real size).
3. **Model fit ≈ params_B × bits_per_weight / 8 GB** (Q4_K_M ≈ 4.5–4.8
   bits/weight effective, so 7B ≈ 4.2 GB, 14B ≈ 8.5 GB, 32B ≈ 19 GB, 70B ≈
   40 GB).
3b. **For diffusion models, price the bill from actual file sizes, not param
   math** — the total is diffusion UNet/transformer + text encoder + VAE, and
   quantized variants change it per component. Get exact bytes from the HF
   tree API per subfolder:
   `https://huggingface.co/api/models/<org>/<repo>/tree/main/<subdir>`
   (returns `size` per file). Also check the upstream org repo and community
   ConvRot/GPTQ/quantized mirrors — the quant set is often what makes a card
   fit. General web search is unreliable for model names (ambiguous words
   return literal results); hit the HF API directly:
   `https://huggingface.co/api/models?search=<name>`.
4. **Context is the second bill**: KV cache ≈ layers × kv_heads × head_dim ×
   2(K+V) × bytes/token — rule of thumb ~0.5–1 GB per 8k tokens for a 7–8B,
   several GB for 32B+. A model that "fits" at 4k may not fit at 32k.
5. **Answer shape**: state the card's actual VRAM, the fit verdict per model
   size at Q4, and the practical context ceiling. If the card is too small,
   name the next-realistic option (a 24 GB card fits 32B Q4 with big context)
   rather than vague encouragement.

## Pitfalls

- **Offload-to-RAM is not free context**: spilling layers to system RAM
  (llama.cpp `--n-gpu-layers`) technically extends capacity but throughput
  collapses on weakly-supported platforms (Intel Arc, T4-class cards) — say
  "technically fits, practically unusable" rather than implying it works.
- **Check the fleet, not one box**: the user's answer may be "the other GPU
  already sitting in the lab" — sweep known hosts' `/system_stats` before
  recommending a purchase.
- **Hardware memory goes stale**: if notes say a card was sold/upgraded,
  verify live or ask; don't price a recommendation on a GPU that may be gone.
- **For sparse MoE, price VRAM by TOTAL params, judge speed by ACTIVE** —
  all expert/embedding weights stay resident even when only a few B fire per
  token (some "Flash"-named models are 100B+ total with ~6B active, plus big
  n-gram embedding tables). Don't infer a small footprint from a
  fast-sounding name or from dense-size quant math.
- **Toolchain support age is part of the fit** — CUDA 13.0 dropped build
  targets for Maxwell/Pascal/Volta (pin CUDA 12.x wheels — a frozen,
  forever-shrinking path); Turing (sm_75) and newer stay on current builds. A
  bigger Volta card can be a worse home for a living stack than a smaller
  Turing one.
- **Multi-card benchmarks don't transfer 1:1 to one card**: tensor-parallel throughput scales with each card's own memory bus, so expect roughly half the per-card rate from one card vs the guide's 2-card headline number (and reduced context). Always state single-card extrapolations as estimates.
- **The allocator ceiling is the physical VRAM — it can't be raised**, only
  defended: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` fights
  fragmentation; ComfyUI's `--disable-smart-memory`/`--reserve-vram` change
  release policy, not capacity. Beyond the ceiling the only path is
  offload/streaming to system RAM (see offload pitfall above). If a model
  needs more resident weights than the card has, the answer is a bigger card
  in the fleet, not a config flag.
