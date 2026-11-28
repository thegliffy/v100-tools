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

## Planned: volta-forever

Planned: **volta-forever** (nbald/volta-forever) — a CUDA-13 compat layer to get
Volta onto modern CUDA. Spiking the build now; results will land here.

## License

MIT — see [LICENSE](LICENSE).
