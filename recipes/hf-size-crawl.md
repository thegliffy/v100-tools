# Bulk model-size crawl (HF API, no downloads)

For "list recent MoE/LLM models by size with GB sizes" style asks — enumerate dozens of models
programmatically instead of reading model cards one by one.

## Endpoints (anonymous works)

- `GET https://huggingface.co/api/models/<repo>` — returns `safetensors.parameters`, a
  dtype→param-count breakdown. Gives exact total params and real on-disk size with zero downloads;
  one call per repo, so it beats the recursive tree API for bulk lists. Compute on-disk GB as
  Σ params×bytes/param over the breakdown using: F32 4, BF16/F16 2, F8_E4M3/F8_E5M2 1.0,
  U8 (MXFP4 packing) ≈ 0.53, I4 ≈ 0.53, I32 ≈ 0.66.
- `GET https://huggingface.co/<repo>/raw/main/config.json` — dims for the expert math. Check
  nested `text_config` first for VLMs (and some MoE families put the real config there).
- Gated repos: the metadata APIs may still return data (`gated: auto` repos return tree sizes fine)
  but `resolve/` DOWNLOADS 401 without a token — and `curl -sSL -o file` writes the ~148-byte JSON
  error body into the target file and exits 0, so a gated repo "downloads" silently as garbage.
  Check the `gated` field on the single-repo API before choosing a download source, and verify every
  real download by byte count / sha256 against the API-reported size or LFS oid. Read tokens are saved
  at `~/.cache/huggingface/token` on gliff250 and vulcan (account gliffy2, mode 600); on a fresh host,
  ask the user for one or switch to an ungated cook.
  - **xet-backed repos**: byte-range resume (`curl -C -`) is unreliable — error bodies land in the file;
    use plain authenticated GET of the whole file, no resume flag.
  - The tree API's top-level `oid` can be the git-blob sha1 (40 hex) on xet repos — the actual content
    hash for checksum files is `lfs.oid` (64-hex); sha256sum -c rejects the 40-char one with
    "no properly formatted checksum lines".
  - Verify hash/checksum files ON DISK after writing them through the agent text channel — long hex
    strings can arrive as literal asterisk placeholders; length-check before trusting a verify pass.

## Single-repo on-disk totals (pre-fit check)

The plain model API's `siblings` entries report size 0 — pass `?blobs=true` on the single-repo endpoint or every size sums to zero and the fit verdict is garbage. For single repos this is the fast path; the breakdown-based method above is for bulk crawls.

## Runtime-fit notes: 1Cat-vLLM / incoai ecosystem

- The published wheel targets **SM70 (V100) only** and requires at runtime: glibc ≥ 2.38, Python 3.12, PyTorch 2.10 + CUDA 12.8 toolkit, ninja (TileLang JIT compiles at runtime). Verify all four on the host before planning a serve.
- **GGUF-adapter and mixed-load features postdate the release wheel** — any plan that serves a GGUF ladder through 1Cat-vLLM needs a source build; the wheel alone runs the native (NVFP4) path only.
- **Engram/host-RAM residency applies only to GGUF ladders.** Native NVFP4/FP8 checkpoints want full weight residency on GPU VRAM — a 2×32 GB box can't serve a 200 GB native model whatever its RAM; the published native-path numbers are 8-GPU rigs.
- GLM-5.3-Flash NVFP4 checkpoint ≈ 205 GB on disk — their audited config is TP4/PP2 across **8× V100-32GB**. A 2×32GB box cannot hold those weights in VRAM; on such a box the model rides the engine's GGUF+RAM-resident-expert path (source build), not the NVFP4 checkpoint — but that path only works for archs in the fork's GGUF adapter scope list (check before promising a run; glm4moe is in scope, glm5-next was NOT, which is why GLM-5.3 runs nowhere on a 2-GPU box).
- DFlash2 drafters for the big families are published ungated on HF under the `incoai` org (safetensors + `-GGUF` variants) — check there for a drafter before accepting drafterless throughput on a spec-decode-capable engine.
- Serve-box prerequisites the engine docs assume but hosts lack: `/dev/shm` must be a REAL tmpfs mount (sized to the model pool) or engine startup dies on shared-memory permission errors; big-RAM boxes get `--prefill auto:32768`, and on dual-socket Xeons set `--pool-workers` to the local socket's core count (cross-socket expert workers measure slower).

## Recency-window discovery ("what has been released in the last N months")

When the user pins a release window, do not hand-pick candidates from memory — enumerate:
for each frontier-lab author, `GET https://huggingface.co/api/models?author=<org>&pipeline=text-generation&sort=createdAt&direction=-1&limit=50`,
filter client-side on `createdAt`, then size each survivor with the single-repo API above.

**Pitfall: the list endpoint does not return the safetensors breakdown** (it returns `createdAt`,
downloads, likes — sizes come back empty). Filtering list rows on inline size data silently drops
everything and looks like "no releases in window." The list pass is for DATES ONLY; sizes come from
the per-repo call. Cover the full lab set (labs outside the classic Qwen/Gemma/GLM/DeepSeek/Kimi
watch-list — StepFun, MiniMax, Tencent, xiaomi, SeaAI, InternLM, mistralai, Cohere, nvidia, google,
meta — all ship window-relevant MoEs).

## Expert-share formula (storage, per layer)

expert_params = n_moe_layers × [ (n_routed + n_shared) × 3 × hidden × inter ]

- c=3 = SwiGLU gate+up+down (near-universal for modern MoE).
- n_moe_layers: subtract `first_k_dense_replace` from total layers; if `moe_layer_freq` is a list,
  count the 1s.
- Shared experts use their own dim when given (`shared_expert_intermediate_size` /
  `moe_shared_expert_intermediate_size` / `shared_intermediate_size`; 0 = none).

Field aliases vary per framework — scan for any key matching expert/moe/inter/top_k/shared/routed/
dense plus: routed = n_routed_experts | num_local_experts | num_experts; active =
num_experts_per_tok | top_k_experts | top_k; inter = moe_intermediate_size |
expert_intermediate_size | expert_dim (bare `intermediate_size` IS the per-expert dim when every
layer is MoE); hidden = hidden_size | d_model | dim | hidden_dim; layers = num_hidden_layers |
n_layer | num_layers.

**Sanity gate (mandatory): computed expert params must be 10–102% of the actual total params from
the API breakdown.** Outside that band the config lies (latent-MoE variants, alias mismatch,
hybrid dims) — mark share "n/c", estimate ≈95% with a flag, and note which models were flagged.

## GB reporting rules

- Full-model GB: if the API breakdown shows the repo ships pre-quantized (U8/F8/I4 dtypes), the
  native on-disk size IS the practical floor — cite it. Otherwise Q4-class ≈ 0.55 GB per 1B params.
- Expert-only GB = share × the same size basis (this is the host-RAM number for expert-offload
  engines). Present both per row, plus the share %.

## Execution shape

Run the crawl in execute_code with stdlib urllib (or requests), ~0.1 s sleep between calls, append
rows to a workspace JSON per batch, then sort/aggregate in Python — never in your head. Sort the
final list ascending by total params unless told otherwise. Expect ~50 models to fit comfortably in
one crawl cell; keep the per-model config digests in the JSON so a failed parse can be redone
without re-crawling everything.

Download execution: bulk pulls run ON MONETA (the library host) via its `~/hfvenv` (huggingface_hub + hf_transfer, token present) into `/data/Models`. moneta↔vulcan have no direct ssh keys between them and vulcan lacks sshpass — move files with hub-orchestrated tar-pipes (`ssh <src> tar cf - -C <dir> <sub> | ssh <dst> tar xf - -C <dir>/`), never remote→remote rsync.
