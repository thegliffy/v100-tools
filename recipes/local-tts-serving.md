---
name: local-tts-serving
description: "Use when deploying or serving open TTS models on GPUs."
version: 1.0.0
author: hermes-agent
license: MIT
platforms: [linux, macos, windows]
metadata:
  hermes:
    tags: [tts, audio, rocm, deployment, inference]
    related_skills: [local-llm-model-fit, self-hosted-voice-assistant, comfyui-server-triage]
---

# Local TTS serving

Use when installing, running, or serving an open TTS model (MOSS-TTSD/TTS family, F5-TTS, Kokoro, Dia, XTTS, CosyVoice) on a fleet GPU host, wiring one into Hermes/Open WebUI, or checking which TTS model fits which card.

Install and run open-weight TTS models on fleet GPU hosts, then (optionally) wrap them as OpenAI-compatible services for Hermes/Open WebUI. TTS models are mostly small — the real work is host selection, ROCm environment setup, and verification.

## Fit anchors (measured on-disk weights, via HF tree API)

| Model | Weights | Notes |
|---|---|---|
| Kokoro-82M | ~0.03–0.3 GB | runs on CPU even |
| XTTS-v2 | ~2.1 GB | `.pth` files — include that extension when summing trees |
| Chatterbox (0.5B) | ~1–2 GB | gated repo, estimate only |
| CosyVoice2-0.5B | ~4.9 GB | |
| Dia-1.6B | ~6.4 GB | fp32; fp16 halves it |
| F5-TTS | ~6.7 GB | includes wav2vec2 + vocoder |
| MOSS-TTSD-v1.0 (8B) | ~16.7 GB | needs a ≥24 GB card if anything else lives there |

## Procedure

1. **Pick the host by live sweep, not memory**: Comfy hosts → `curl http://HOST:8188/system_stats` (devices/vram_free); otherwise ssh + nvidia-smi/rocm-smi/amd-smi. Check host **RAM + swap too** — on shared GPU boxes host RAM is often the binding constraint (a resident ComfyUI can hold most of a 32 GB box; loading worked anyway via swap, but watch it).
2. **Size models from the HF file tree** (`/api/models/<org>/<repo>/tree/main?recursive=true`, sum weight extensions incl. `.pth`/`.onnx`). Gated repos return 401 without a token — mark those sizes as estimates and say so.
3. **Match the GPU's proven torch build**: find the working venv on that host (e.g. Comfy's) and note its torch/hip version. Make a dedicated venv for TTS — never pollute the prod venv with transformers pins. Install torch from `https://download.pytorch.org/whl/rocmX.Y` (or cu12x) FIRST, then the repo package — an already-installed +rocm local version satisfies the repo's `torch==X` pins, while installing the repo first with a CUDA-pinned extra drags in multi-GB nvidia wheels on a ROCm box. The public index may not carry the exact version the prod venv has; any current index wheel for the right ROCm series is fine.
4. **Run downloads and builds as background jobs on the target host** (nohup on the remote, logs to files, poll with checkpoints) — models here are GB-scale and the user wants checkpointed interim status.
5. **Prefer the repo's local `assets/` for reference audio** — vendor demo buckets (aliyuncs et al.) stall or time out from here.
6. **MOSS-TTSD conversation format**: in `mode="continuation"` each conversation must have an EVEN number of messages (user+assistant) — and the processor raises a bare ValueError from XOR parity checks if you get it wrong. The text_to_generate segments MUST carry the `[S1]`/`[S2]` speaker tags (the proven smoke script works because its transcript lines are tagged). Single-message `mode="generation"` (plain text, odd length) also works for single-voice narration without any reference. R9700 decode measured ~21 tok/s with the model resident.
   - **Multi-line narration → reference-continuation against ONE reference clip for every line**: direct `mode="generation"` picks its voice fresh per call, so a multi-line script comes out as different narrators — anchor every line to one reference clip + its transcript.
   - **Reference tensors passed to `encode_audios_from_wav` must be row shape `[1, samples]`** — soundfile returns `[samples, channels]` (`always_2d=True`), so transpose FIRST, then mean channels along dim 0, and resample on the `[1, T]` shape. Feed it a `[samples, 1]` column and the encoder returns ZERO frames silently — the crash only appears later as a confusing tensor size-mismatch in batch assembly. Cheapest fix: write clone refs `-ac 1` mono at the ffmpeg step.
7. **Smoke-test the README's minimal example end-to-end** (model from local path, `trust_remote_code=True`). On ROCm skip flash-attn and use SDPA (honor the README's `enable_cudnn_sdp(False)` hint). Single-stream reference-continuation on the R9700 decodes at ~20 tok/s — fine for batch, marginal for realtime.
8. **torchaudio ≥2.10 has no built-in audio backends — load/save goes through torchcodec, which is CUDA-only on PyPI (needs libnvrtc) and absent from the ROCm pip index.** On ROCm hosts, patch entry-point apps to use soundfile for file I/O (keep torchaudio.functional resample — pure tensor ops). bigscreen's `clis/moss_ttsd_app.py` clone already has this patch (soundfile in `_load_audio`). Gradio `.select`-bound handlers also fail via gradio_client API calls (EventData injection) — drive the web UI with a real browser instead. When automating a Gradio UI, dispatch the full pointer-event sequence (pointerdown/mousedown/pointerup/mouseup/click) on the actual interactive element — a bare `click()` on a wrapper div won't fire the svelte handler — and keep each automation call short: long in-call polling loops drop the browser-control websocket, so wait between calls and poll server-side logs instead.
9. **Verify output is real audio, not silence**: rms/peak check via python `wave` + `audioop`; content can't be checked without an ASR model. Copy samples out of scratch (24 h prune) to a durable dir before delivering with MEDIA:.
10. **Serving**: MOSS-TTSD-family repos already pull fastapi/uvicorn; a thin OpenAI-compatible wrapper around the processor/model pipeline is the path for wiring into Hermes `tts.providers` or Open WebUI. Add a systemd user unit only when the user asks for standing service.
11. **Publishing for the user's phone/off-LAN device**: when the user says they can't reach the UI from their phone, it's network topology (the phone isn't on the service's LAN segment) — don't hand out the LAN IP or blame a stale browser tab. Route through the fleet Caddy host (moneta) with its own DNS A record, following the gliffy-stack-standup conventions (no wildcard DNS; ACME self-heals after the record lands; for LAN-only use an AdGuard DNS rewrite via docker exec + `tls internal` on the site block). Verify the chain from the proxy host itself (curl proxy→backend port) before reporting success, and treat Gradio's built-in `share` tunnel as best-effort only — it depends on an external relay; the Caddy route is the durable one.

## Serve pitfalls

- `cat file | ssh host 'cat > /tmp/x'` through the agent terminal can land 0-byte silently — verify size on the remote before running a pushed script.
- `cp -a src dst/name` when `dst/name` already exists nests the copy one level down — only mkdir the parent.
- du -sb differs slightly across filesystems (dir block accounting); compare file counts + rsync integrity, not raw du bytes.
- Volta sm70 is fine on current torch (2.14 cu126): fp16 and even bf16 matmul work. Use a dedicated uv venv, torch first.

## Fleet placement (current)

- **Voice cloning recipe (Paul Harvey shorts, Nov 2026):** yt-dlp (uv tool) bestaudio of a clean studio reading → 15-20 s trim + `highpass,afftdn,loudnorm` mono ref → faster-whisper (`uv run --with faster-whisper`) transcript → MOSS-TTSD continuation per line on bigscreen (`~/moss-tts/ph_moss.py`, one resident run, `[S1] reftext [S1] line` user msg + same ref as assistant audio). Cut the ref on WORD-level timestamps (`word_timestamps=True`) at pause boundaries — segment-level timestamps drift mid-word and a ref starting mid-word derails the clone; and transcribe the PROCESSED trim so the prompt transcript matches the ref audio exactly. Unload Comfy (`POST :8188/free`) first when Wan models are resident. ASR-check outputs before assembly. silenceremove on this ffmpeg build has no `window_duration` — use `stop_periods=-1:stop_threshold=-40dB:stop_duration=0.3`.

- **Voice lane MOVED TO VULCAN card1 (2026-11-25 night, bigscreen down):** model at `vulcan:/data/models/MOSS-TTSD-v1.0/moss_ttsd_v1` (inner dir RENAMED — the repo dir name `MOSS-TTSD-v1.0` contains dots, which breaks HF remote-code relative imports under transformers 4.56: cache package becomes `transformers_modules.MOSS-TTSD-v1` → ModuleNotFoundError; a valid-identifier dir name fixes it). Dedicated venv `/data/comfyui/mossvenv`: torch+torchaudio from cu126 index (same pair versions as comfy venv, e.g. 2.11.0+cu126) + **transformers==5.0.0 pinned — the repo README pins 5.0.0; 4.56 AND 5.24 both break the remote code (cache-kwarg/ModelOutput/IMAGE_PROCESSOR_MAPPING whack-a-mole)**. Also patched the HF-cached MOSS-Audio-Tokenizer config (`~/.cache/huggingface/modules/transformers_modules/OpenMOSS-Team/MOSS-Audio-Tokenizer/<hash>/`) `PreTrainedConfig`→`PretrainedConfig`. Night script `vulcan:~/moss-tts/ph_night.py` + `run_moss.sh`, ref `~/moss-tts/ph_ref.wav/.txt`. Measured: model load ~70 s, ~4-5 s per VO line on V100 (sdpa, bf16) — 30-line night batch in ~4 min. Launch long MOSS runs by BACKGROUNDING THE SSH ITSELF from gliff250 (ssh holds the session open); `nohup/setsid ... &` inside a single ssh command frequently dies with no log on vulcan.
- MOSS-TTSD-v1.0 lives on bigscreen (Radeon AI PRO R9700 32 GB, ROCm): venv `~/moss-tts/.venv`, model `~/models/MOSS-TTSD-v1.0`, test script `~/moss-tts/moss_smoke.py`. (Historic — bigscreen offline 2026-11-24+; vulcan lane above is live.) Shares the card with Comfy only while Comfy holds small models (moss-image pool ~5 GB + MOSS ~17 GB fits); with **Wan 14B resident in Comfy there is no room for MOSS** — unload Comfy first via `POST http://10.0.2.11:8188/free` with `{"unload_models": true, "free_memory": true}`, or run MOSS while the GPU is idle.
- **MOSS-TTSD standing service lives on BIGSCREEN now (moved 2026-11-22)** so vulcan's cards stay on the Inkling serve: systemd user unit `moss-tts.service` (enabled+active), FastAPI wrapper `~/moss-tts/serve_moss.py`, `http://10.0.2.11:8300` (`/v1/audio/speech` OpenAI-compatible + `/tts` + `/healthz`), real-audio verified. First launch died on `EOFError: marshal data too short` — corrupt `.pyc` in the venv (bigscreen's known unreliable cached reads); fix = wipe `__pycache__` under the venv and set `Environment=PYTHONDONTWRITEBYTECODE=1` on the unit. The old vulcan unit (was :8300, CUDA_VISIBLE_DEVICES=1) is disabled+stopped. Shares bigscreen's card with Comfy per the fit note above. fp16. Default voice anchored to reference_02_s1 + transcript; override per call with `reference`/`reference_text` (repo asset names or abs paths).
- **MOSS stays for speech — user likes its output quality.** The Radiance engine (see fleet-ops) has NO MOSS-TTSD architecture and cannot host it; Radiance is an option for image/video/music on this card, not a migration path for TTS. Don't re-pitch engine swaps for MOSS.
- `huggingface_hub` ≥2.x ships the `hf` CLI built in — the `[cli]` extra is gone (harmless warning).
