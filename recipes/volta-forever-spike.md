# volta-forever spike on vulcan (2026-11-28)

Spike of [nbald/volta-forever](https://github.com/nbald/volta-forever)
(Apache-2.0) on the fleet's Volta box: a compatibility layer in front of
NVIDIA's driver library that translates sm_80/sm_75 machine code down to
sm_70, so unmodified CUDA-13 programs run on Volta. This is a different lever
than the CUDA-12 pinning / SM70-fork routes in the sibling recipes.

## Environment

- vulcan: 2x Tesla V100-PCIE-32GB, driver 580.178.04, Ubuntu 24.04 — exactly
  the layer's tested configuration. Host gcc 13.3 works as-is (the repo's
  gcc-14 note is Fedora/newer-Ubuntu-specific).
- Rust needed: yes — rustup, minimal profile, standing install
  (`~/.rustup`/`~/.cargo`, cargo 1.100.1).
- No CUDA 13 toolkit install required: the layer wants CUDA **12.9.2 runtime
  redists** (plus 13.5 redists for test builds), fetched by
  `scripts/fetch-all.sh redist` into `toolkits/`.
- Clone: `/data/volta-forever` @ `e9cb537609fcc820ab04196db0f3ea4cf46de735`
  (main, 2026-11-27 — includes release 0.1.6 + post-release fixes).

## Build

`scripts/build.sh` — clean. Note: `scripts/build-forwarders.sh` must run
**after** the redist fetch (run before it, it fails; run after, it's clean).

## Test results (measured on the box)

- Full CI job mirrored (fmt, clippy, unit, sass, proxy, forward, launcher,
  python, installer): all green — unit **560 passed**, sass `compare.sh`
  **18/18** cubins byte-identical to the Python reference, proxy/forward/
  launcher/installer suites ok.
- One failure, environmental only: `tests/python/triton_tc.py` 86/87 — the
  failing case injects a fake non-Volta GPU via `VF_TRITON_TC_GPUS`, which by
  design is ignored when the NVIDIA driver is present. Can't pass on a real
  Volta box.
- Physical GPU suite `tests/gpu/run.sh 1`: **233 PASS / 0 FAIL**.
  `tests/gpu/forward.sh` on GPU1: **34 PASS / 0 FAIL**. `vf doctor`: all ok.

## Smoke test — unmodified CUDA-13 torch on Volta

1024×1024 fp16 matmul ×500 on GPU1, both arms torch 2.14.1:

| arm | steady ms/iter | max err vs CPU-fp64 ref | first call |
|---|---|---|---|
| cu130 wheel through the layer (`vf venv`) | 0.044 | 0.062 | 0.27 s (cold translate) |
| native cu126 baseline | 0.045 | 0.061 | — |

Layer arm saw capability (7,5) as documented; cuBLAS forwarded to 12.9.2; one
emulated kernel (torch's randn `DistributionNormal`, 32 instructions added —
logged, expected). **Verdict: native parity.**

## Benchmark feasibility

- The repo's own `vllm.sh`/`sglang.sh` use Qwen2.5-0.5B (~1 GB) and run through
  the launcher — fits a busy GPU1 at `gpu_memory_utilization ≤ 0.35` alongside
  a live lane. First cold run pays minutes of PTX JIT, then caches; SM sharing
  just slows both sides while other jobs are busy.
- The README-headline 35B-A3B pair (incl. 1Cat-vLLM comparison) needs ~20 GB+
  → only on a fully idle lane.

## Head-to-head benchmark (2026-11-28, same GPU, same checkpoint, same protocol)

Arm A = mainline vLLM 0.34.0 through the layer (vf venv, cu130-era stack) ·
Arm B = 1Cat-vLLM 1.5.4+cu128 fork native (published SM70 wheel, fresh install).
Both sequential on GPU1 alongside the live ComfyUI lane, same
Qwen2.5-0.5B-Instruct checkpoint (sha256 `fdf756fa…`, staged on moneta first),
identical flags, `vllm bench serve --dataset-name random` 512-in/128-out,
seed 42, temp 0, fresh server + cold prefix cache per arm, both warmed
identically before measuring.

| Metric | Arm A (mainline via layer) | Arm B (1Cat fork native) |
|---|---:|---:|
| c=8 agg output tok/s | **1866.0** | 1600.5 |
| c=8 per-req tok/s median | **235.0** | 201.0 |
| c=8 TTFT mean/median ms | **108.8 / 116.4** | 118.4 / 119.1 |
| c=8 TPOT mean/median ms | **3.45 / 3.39** | 4.09 / 4.15 |
| c=1 agg output tok/s | **348.5** | 263.6 |
| c=1 per-req tok/s median | **351.5** | 264.5 |
| c=1 TTFT mean/median ms | 31.5 / 30.5 | **28.8 / 27.6** |
| c=1 TPOT mean/median ms | **2.64 / 2.63** | 3.59 / 3.56 |

Layer arm won throughput ~17% at c=8 and ~32% at c=1 (decode-limited: TPOT
3.4 vs 4.1 ms); the fork's only edge is a ~3 ms TTFT edge at c=1. Gap held on
every repeat pass (Arm A c8: 1865/1870/1870; Arm B c8: 1579/1609/1601 —
repeats on a fixed seed inflate via prefix-cache hits). Cold start through the
layer: 1m56s to health on first-ever start, 43–49 s after translation caches
warm; first request 764 ms then ~200 ms. 1Cat's only SM70 profile
(`qwen38_27b_nvfp4_dflash2`) is 4×V100-SXM2 TP4 + drafter — doesn't apply to
single-GPU 0.5B, both arms ran stock. **Caveat:** this compares shipping
stacks — engine bases differ (vLLM 0.34.x vs fork's 0.21.1), so it is not a
shim-vs-native isolation at equal engine version.

## Checkable logs

All under `vulcan:/data/volta-forever-spike/`: `steps.status` (per-step rc),
`step-*.log`, `rust.log`, `gpu-run.log` + `gpu-run.status`,
`gpu-forward.log`, `test-root/logs/` (233 per-case logs),
`smoke-through-layer.log`, `smoke-native.log`, `venv-setup.log`.
