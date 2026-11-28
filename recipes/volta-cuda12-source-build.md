# Strata on Volta / V100

Volta rides the **CUDA 12** packages — CUDA 13 dropped Pascal/Volta (its
packages are sm_86/sm_89/sm_120 + PTX), which is exactly why upstream still
ships a CUDA-12 engine. Check the family's CUDA backend arch list BEFORE
planning a source build: families whose backend covers sm_70 (inkling is
sm_70..sm_121a) run straight off the published package on a Volta box, no
build. The community path below — build locally with the SM60 experimental
gate on a CUDA 12 toolkit — is only for engines whose packages actually lack
the arch (dsv41). Proven on vulcan (2× V100-PCIE-32GB, 251 GB RAM, driver 580-server,
CUDA 12.0, DeepSeek-V4.1-Flash IST-DAS 2.00bpw, TP2).

## Build the dsv41 engine
1. Clone Strata (main). third_party/llama.cpp is fetched as a zip by setup —
   `git submodule update` fails (it's not a submodule); setup's
   `get_llama_cpp()` downloads `LLAMA_CPP_COMMIT` from setup.py as a zip.
2. Toolchain: CUDA 12.x (Ubuntu nvidia-cuda-toolkit 12.0 works),
   `cmake ninja-build unzip python3-venv`, and export
   `CC=gcc-12 CXX=g++-12 CUDAHOSTCXX=g++-12` (g++-13 is too new for CUDA 12.0).
3. Build:
   cmake -S . -B build-dsv41 -G Ninja -DCMAKE_BUILD_TYPE=Release \
     -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON \
     "-DCMAKE_CUDA_ARCHITECTURES=70-real" -DSTRATA_EXPERIMENTAL_SM60=ON \
     -DSTRATA_GGML_DIR=third_party/llama.cpp
   cmake --build build-dsv41 --target strata-dsv41 -j$(nproc)
4. Hand it to setup with `STRATA_DSV41_EXE=<path to strata-dsv41>` (env, also
   honoured by `strata launch`) or `--dsv41-package <file>`, or put the file in
   `engine-dsv41/`.

## Setup invocation used (non-interactive)
python3 setup.py --setup --family deepseek41 --model IST-DAS-2.00bpw \
  --models-dir /data/models --gpus 0,1 --cuda 12 --yes --no-start --parallel 32
- Setup wants a venv with pip (python3-venv) — run it via ./setup.sh so it
  builds its own venv, don't invoke setup.py with bare system python.
- 258 GB download (weights + ~111 GB n-gram table + drafter); set up a
  dedicated LVM data LV for it, not the small root disk.
- Run it in background with a log file and a marker; watch a marker file or a
  log grep, not `pgrep -f "setup.py --setup"` from inside an ssh heredoc — the
  watcher matches its own ssh command line (same trap recorded in
  strata-moneta-ops).

## Measured on vulcan (first Volta box reported)
- The sm_70 build compiles and links clean (186/186 targets) — Volta-guarded
  kernels are present behind STRATA_EXPERIMENTAL_SM60.
- Cold first load ~50 min on the SAS spindle (the log prints "still starting
  (N s)" every 20 s — healthy, not stuck). RAM (251 GB) then caches the entire
  weight set, so steady-state reads are basically free.
- ~11.5 t/s decode, ~136 t/s prompt on 2× V100 — beats the published RTX 5070
  numbers (4.7 / 121).
- The DSpark drafter showed draft_n 0/0 (never activated under `--dspark auto`)
  — investigate MTP acceptance before promising speculative-decode gains.

## Live operation on vulcan
- The serve proxy (serve/server.py) binds 127.0.0.1 only — LAN clients hitting
  http://<host>:8080 get refused; reach it from the box itself or through a
  persistent `ssh -N -L 18080:127.0.0.1:8080` tunnel from gliff250. The proxy
  launches the engine as its child, so killing the proxy takes the engine with
  it and costs a full cold reload (~50 min) — tunnel instead of restarting
  just to rebind the port.
- `./bench.sh` (tools/strata_bench.py) benches the already-running instance;
  its "3–10 minutes" estimate is the author's hardware — plan 45–90 min on
  Volta. Mid-bench the engine can sit at near-idle CPU / 0% GPU while one
  serialized request grinds through the single-stream Volta path — that is
  healthy, not a hang; don't kill it. (`strata bench run`'s standard protocol
  is a separate profile for deepseek41 — community reports may use measured
  single-shot runs.)

## The main engine on vulcan too

The community build path isn't dsv41-only: the main engine (Unsloth ladder,
`--family unsloth` in setup) also builds and runs on the Volta box
(`engine-cuda12/`, archs [70]-real, CUDA 12.8 toolkit, vision on GPU). Setup
gates the UD-Q4/Q5/Q6_K_XL and Q8_0 tiers behind engine ≥0.1.44 — big-RAM
Volta boxes can run the near-reference top tier fully RAM-resident.

## 1Cat-vLLM — the SM70-prioritized vLLM fork

1CatAI/1Cat-vLLM (Apache-2.0, actively developed) is a vLLM fork treating
Volta/SM70 as first-class where mainline dropped it: GGUF checkpoints on
supported archs, DSpark5/Engram/MTP spec decode, self-contained SM70 wheels
under CUDA 12.8, and an attention path rewritten ~3.4× for V100. Published
numbers on their 4× V100-32G nodes: Qwen3.8-27B NVFP4 + DFlash2 ~229–260
tok/s, Flash-Next NVFP4 + MTP4 ~138 tok/s (~3.2× over the no-spec baseline),
DeepSeek-V4.1-Flash IQ2_XXS + Engram + DSpark5 ~200 tok/s code/JSON. vulcan
is a 2-card rig (half their GPU pool) — those are ceilings, not expectations
here, but they confirm the shape: on big-RAM Volta boxes the fast lane is
GPU-resident rung + stacked spec decode.

### Installing it from source on vulcan
- Don't shallow-clone for a `pip install -e .` build: vcs_versioning/setuptools_scm
  probes git (`git status`, `git describe`) and times out on huge shallow
  checkouts, killing the build. Either clone full-depth, or pass
  `SETUPTOOLS_SCM_PRETEND_VERSION=<x.y.z>` (with build isolation on).
- `--no-build-isolation` requires the build toolchain present in the target
  venv — `python3 -m venv` does not include setuptools; install
  `setuptools wheel` into the venv first, or keep isolation on.
- Never trust a success marker echoed after a piped step (`pip ... | tail && echo OK`):
  `tail` exits 0 even when pip failed, so the marker lies — verify the artifact
  (import the package / file exists) before telling anyone the build ran.

## Inkling-2-Mini on vulcan — published package, no build

**Status 2026-11-23: vulcan was reimaged and its Inkling serve is retired for good — the box is media-only per the user, and the on-box strata install + engine caches were wiped. Trevor-brain reroute pending user decision.** Historically, vulcan card 1 was dedicated to this Inkling serve (Trevor's brain); the MOSS-TTSD voice unit that briefly lived on card 1 is disabled — the voice lane moved to bigscreen (see local-tts-serving).

The official Terminal is installed on vulcan (`install.sh` from the latest
release → `~/.local/bin/strata`) and the inkling shape engine is cached under
`~/.local/share/strata/components/shapes/<family>/engine/<ver>-linux-x86_64-cuda-cuda12/`
— reuse it; `strata launch` reuses the cache instead of re-fetching.

Thinking Machines Inkling-2-Mini: looped MoE (8 dense + 10 looped + 2 final
layers, 128 experts top-8, 26.4B total / 3.4B active), packs SQ-10/15/20 plus
a Vision pack, DSpark drafting built in. The upstream family module pins a
sha256 per pack — verify the on-disk copy against it after any host-to-host
copy, before trusting the run.

Measured, 1× V100-PCIE-32GB, SQ-20 fully VRAM-resident (15.7 GB experts, 0 GB
host tier), DSpark on, 32K context, vision on GPU, standard-v1 n=3 medians:
- prompt-4k 1494 in / 51.2 out, TTFT 2.45 s; prompt-16k 1461 / 46.5, TTFT 9.53 s;
  short prompt 57.0 out, TTFT 0.18 s; sanity 12/12.
- 4-way parallel-mixed-v1: 60–76 tok/s aggregate vs ~49 serial — concurrency
  buys little on a single Volta card; don't promise tenants a scaling win there.
- Upstream's published V100-32GB row for the same pack is 2287 in / 70.5 out.
  vulcan measures ~35% below on prefill and ~20% below on decode; theirs are
  peak readings on a different board and vulcan's PCIE cards sit near 1230 MHz
  under load. State the gap plainly — don't average it away.
- **Production lane (2026-11-22):** the serve now runs at 131072 context, LAN-bound with an API key (`--access lan --port 18080`, launch preset `inkling-131k`; key on the hub at `~/.hermes/../..`/tmp/vulcan-inkling.key + in Trevor's profile config) — it is Trevor's brain. Direct Bearer probe re-check at 131K: short-decode wall ~44 tok/s, 4k-prompt prefill ~1.5k tok/s cold and ~0.23s on prompt-cache hit — no regression vs the 32K medians. The OLD in-repo `strata bench run --url` on vulcan refuses plain-HTTP URLs ("remote connections require HTTPS") — run the harness from the hub or probe with curl + the key.
