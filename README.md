# v100-tools

Proven build/serve recipes for our Tesla V100 (Volta sm_70) boxes — the Volta
toolchain playbook: what actually works on these cards, with measured numbers,
pitfalls, and the odd workarounds that make Volta ride modern stacks.

## The fleet

- **vulcan** — 2x Tesla V100-PCIE-32GB (media lane). The HBM2 memory clocks are
  locked low at stock; we unlock them to **1053 MHz** via a systemd unit on the
  box, `v100-unlock.service` (oneshot; a volatile register poke that must be
  re-applied each boot). The unit runs `/data/v100-unlock apply` at boot through
  a drop-in (`v100-unlock.service.d/order.conf`) that pins it after
  `data.mount` and the `nvidia-uvm` device and retries via
  `/usr/local/bin/v100-unlock-boot` (up to 10 attempts, 5 s apart). Cards sit
  near 1230 MHz under load.
- **bigscreen** — parked (RAM failed).

## Toolchain sections (recipes/)

Each file is a battle-tested recipe — procedures plus the failure modes we
actually hit. They originate as internal agent skills, so some cross-references
point at sibling skills that live outside this repo.

- [vLLM serving on Volta](recipes/vllm-volta-serving.md) — the main Volta serving
  path: the 1Cat-vLLM SM70 fork playbook (serving, quant, troubleshooting).
- [Volta CUDA-12 source build](recipes/volta-cuda12-source-build.md) — CUDA-12
  source-build recipe (CUDA 13 dropped Pascal/Volta), 1Cat install pitfalls, and
  measured throughput numbers.
- [GPU context fit](recipes/gpu-context-fit.md) — VRAM math for "can this card
  hold model X / more context?" on Volta-class cards.
- [GPU kernel development](recipes/volta-kernel-development.md) — Volta-era
  mma/dp4a kernel notes and benchmarking workflow.
- [HF size crawl](recipes/hf-size-crawl.md) — bulk model-size lookup via the HF
  API, plus the 1Cat/incoai runtime-fit notes.
- [Local TTS serving](recipes/local-tts-serving.md) — deploying open TTS models
  on GPUs, incl. Volta sm70-on-modern-torch notes.
- [Domain corpus finetuning](recipes/domain-corpus-finetuning.md) — LoRA/QLoRA
  planning and compute estimates, incl. Volta sm70 caveats.

## volta-forever — CUDA-13 compat layer (spiked on vulcan, 2026-11-28)

**[nbald/volta-forever](https://github.com/nbald/volta-forever)** puts a Rust
compat layer in front of NVIDIA's driver library so *unmodified* CUDA-13
programs (PyTorch, vLLM, SGLang, llama.cpp) run on Volta (sm_70) — no fork, no
CUDA-12 pinning. Built on vulcan at commit `e9cb537` (main, 2026-11-27) and
validated per its own procedure; full recipe:
[volta-forever spike](recipes/volta-forever-spike.md).

Headline: unmodified CUDA-13 torch (cu130 wheel) through the layer runs on the
V100s at **native cu126 parity** (1024×1024 fp16 matmul ×500: 0.044 ms/iter vs
0.045 ms native, same accuracy), full CPU CI green, physical GPU suite
233/233, `vf doctor` all ok — driver untouched, live lanes unaffected.

Head-to-head served benchmark (vLLM through the layer vs the 1Cat-vLLM fork,
identical protocol on the same GPU): **the layer won** — ~17% more throughput at
concurrency 8 (1866 vs 1601 tok/s), ~32% at concurrency 1 (349 vs 264 tok/s);
the fork kept a ~3 ms TTFT edge at c=1. Details in the spike recipe.

## License

MIT — see [LICENSE](LICENSE).
