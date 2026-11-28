---
name: gpu-kernel-development
description: Use when writing or benchmarking custom CUDA kernels.
version: 1
author: Hermes
license: MIT
metadata:
  hermes:
    tags: [gpu, cuda, triton, benchmarking, delegation]
    related_skills: [running-llama-cpp-benchmarks, simplify-code]
---

## When to Use

Writing, optimizing, or benchmarking a hand-built CUDA/PTX kernel on a fleet GPU
box — especially quantized-GEMM kernels where off-the-shelf fast paths don't
support the architecture — and running multi-variant optimization experiments.

# GPU kernel development (fleet GPU boxes)

Class of work: writing and benchmarking hand-built CUDA kernels (quantized GEMMs,
dequant pipelines) on fleet GPU boxes. Project home for the Volta quant-GEMM spike:
`github.com/thegliffy/bus-fill` — keep README/RESULTS.md there current with measured
numbers; that repo IS the durable store for kernel details, this skill is the workflow.

## Parallel single-lever squads (user's preferred speedup)

When optimizing a kernel, fan out sub-agents — one lever each:

1. One lever per subagent; instruct each to change ONLY its lever and treat every
   other factor as untouchable. A variant that mixes two levers is worthless —
   single-lever results are what let the parent decide what to combine.
2. Give each child its own scratch dir on the GPU box and pin its GPU via
   `CUDA_VISIBLE_DEVICES` so children don't contend on one card.
3. Enforce a correctness gate before any timing counts (max err vs a CPU reference
   at every batch size). A fast wrong kernel is noise; say so rather than reporting it.
4. Every child runs its own control (the unmodified baseline rebuilt in its dir, on
   its GPU) and reports control-vs-optimized per batch.
5. Children report structured results and copy source files back; only the PARENT
   git-commits. Children never commit.
6. Parent then hand-combines the winning levers into a merge variant and measures it
   itself. Single-lever gains frequently do NOT stack additively (register pressure,
   scheduler behavior) — the merge must be measured, not assumed. The rule also runs
   in reverse: a lever that paid on the original base can turn outright negative on an
   improved base, because its gain was measured against a bottleneck that is now gone —
   once the dominant cost is fixed, every extra instruction on the critical path is
   pure overhead (e.g. extraction shifts the compiler cannot fold into PRMT selectors
   flipped a previously-positive wide-load lever negative). On an issue-bound loop,
   instruction slots are the currency: a lever that saves LSU slots but adds ALU
   instructions loses.
7. Re-verify at least the winning variant's numbers yourself on a quiet GPU before
   they enter the repo — child-run numbers drift under contention. Extend this to
   hard resource-limit claims ("deterministically OOMs at N streams"): re-run a
   fresh instance with the child's own documented flags before publishing the
   boundary — per-instance VRAM fit varies with each instance's flags and
   allocation, and a child's capacity arithmetic can be wrong even when its
   determinism is real (an OOM-at-4 claim across 4/4 instances failed to
   reproduce on the parent's fresh run, which completed the full ladder).

Negative results from a lever are first-class data — record them with the mechanism
(e.g. loads that were already L1-hot/latency-hidden: removing them buys nothing;
ptxas already pipelines one prefetch stage, so software pipelining needs depth ≥ 2
to pay anything).

## Measurement discipline on flaky shared boxes

- When launching a server/daemon on a remote box over ssh (`nohup ... &`), the ssh
  call can hang even though the daemon survived; if the launch call times out,
  verify with pgrep before re-launching — do not assume failure and double-launch.
- Some fleet boxes intermittently kill CUDA processes host-side at context init.
  Don't debug it as kernel behavior — take best-of-N clean runs; a successful
  full run that passes the correctness gate is the only run you count.
- Within-binary run-to-run spread on these boxes is < 0.1%, so single clean runs
  per batch are trustworthy once the environment settles.
- `compute-sanitizer` may be unusable on some boxes (missing libs); correctness
  then rests on the CPU-reference gate plus manual barrier/WAR analysis.
- Toolchain pinning matters per box: know which CUDA toolkit nvcc resolves to and
  which one the reference numbers were built with; never compare across toolchains
  silently.
- Before building a variant produced by a sed/regex substitution, verify the
  substitution actually matched (diff against the original or grep for the new text) —
  a silent no-op yields an unchanged binary that confidently reports "no effect."
- Report ptxas register counts (-Xptxas -v) for both control and variant when a lever
  regresses: equal allocation bands mean it is pure scheduler behavior, not an
  occupancy cliff or spill — the mechanism belongs in the record.

## Hand-written PTX tensor-core rules

- **Verify fragment layouts empirically before writing the real kernel.** Write a
  tiny identity-probe kernel (fill fragments with known values, dump per-lane
  contributions, compare to the spec) — a mis-transcribed layout runs with NO CUDA
  error and computes pure garbage. This cost hours when skipped; the probe costs
  minutes.
- For the Volta `mma.m8n8k4.row.col.f32.f16.f16.f32` layout used by the bus-fill
  kernel: lane sub-group `s = (lane/4) mod 4`, A-row slot `8s+q+4h` with
  `q = lane%4`, `h = lane/16`; B col slot `q+4h`; C scatter
  `row = 8s+(q&1)+(i&2)+4h`, `col = (i&4)+(q&2)+(i&1)`. (Re-probe before trusting
  for a different shape or arch.)
- The Marlin/AWQ magic-bias dequant (prmt + LOP3 building fp16 mantissa bits +
  half2 mul, exact when biases and scale factors are exact in fp16) works on Volta
  and is a large win — dequant instruction count in the mma loop is usually the
  bottleneck at small batch. It only pays inside a kernel that actually uses the
  fp16-mma architecture; on engines whose arch dispatch is dp4a on Volta it is a
  measured no-op end-to-end.
- If `cvt.f16.u8` chains dominate, LOP3-prmt replacement is the lever; the cvt
  path does not fuse into the ALU pipe on Volta.
- Never hand-write 32-bit global loads at non-4-aligned offsets in packed GGUF
  quant block structs (e.g. `block_q4_0.qs` sits at offset 2) — misaligned loads
  are UB on Volta and surface as baffling downstream cuBLAS crashes on multi-
  request prefill. Load bytes and assemble words in registers.

## Triton on legacy archs

Old Triton backends that still target an arch (e.g. Triton 2.2 for sm_70) can
compile a gather/reshape-heavy kernel and produce numerically wrong results —
assertions in MLIR/LLVM on `tl.trans` and value reshapes are the canary. Never
report timings from a kernel that fails the correctness gate; move to raw CUDA
inline PTX rather than debugging Triton's legacy backend.

## Engine-phase squads (patching a real inference engine)

Same squad shape extends to patching llama.cpp and friends: one patch target per
agent (weight-dequant path / activation-side / a different quant format whose
layout the bit-twiddle natively matches — bus-fill's layout is exactly Q4_0).

**Runtime-profile the engine at the target arch BEFORE dispatching the patch
squad** — confirm the lever's architecture is the path the engine actually
dispatches on and that it's hot (instruction histograms from SASS, kernel
time shares from an nsys run at the real model+shape+harness). On legacy
archs the code path a microbenchmark lever targets is frequently dead code
(the fp16-tensor-core layouts are Turing+ only — Volta dispatches dp4a
integer vec-dots at ~1 instruction per 4 values, already beating any
instruction-level rewrite) or already compiler-optimized (ptxas folds
shift+mask chains into LOP3 on its own). Measure first, patch second. Also
note batched runs are dominated by the PREFILL path (dequant-to-fp16 +
cuBLAS pair), not the decode kernel a single-stream profile pointed at.
Isolation rules for multi-agent work on one clone:

- Each agent gets its own clone copy under the data partition (root disks here
  run near-full) and its own server port; nothing shared except the pinned
  toolchain and the source clone (read-only for agents).
- Inference/ladder runs must not overlap across agents: coordinate with a
  directory-as-mutex (mkdir is atomic, rmdir releases, retry with backoff),
  held for the whole server+ladder span. Builds may run concurrently.
- Every agent runs its own unpatched control clone, interleaved ladders, and a
  greedy correctness riddle before timings count. Honest nulls with SASS/profile
  evidence are first-class results — they redirect the program; record them in
  RESULTS.md alongside wins.
- When the user asks status mid-squad, tail the live delegation transcript
  (`~/.hermes/cache/delegation/live/<deleg-id>/task-0.log`) — it logs every
  agent tool call verbatim and shows progress before the completion notice lands.
- Pin every artifact name (fork branch, HF repo IDs, exact filenames via the HF
  API `https://huggingface.co/api/models?author=<user>`) and put them in each
  child's brief before dispatch — never let a child hunt for downloads.
- Before re-running a child's harness yourself, read the script's config interface
  (env vars like BENCH_PORT, argv defaults) and set it explicitly — a harness left
  on its default port can silently measure whatever else is alive, and a
  connection-refused first attempt is the lucky case.
- Once instruction-level levers come back flat because the compiler already
  emitted them, the remaining levers are ABOVE the kernel: CUDA graphs
  (compile-time flag), caching dequantized weights resident in VRAM instead of
  re-dequantizing per call, and speculative decoding (block-parallel drafters).
  Spec decode is the multiplier on bandwidth-bound boxes: it amortizes the
  per-forward-pass weight read across several accepted tokens, orthogonal to
  any codegen lever.
- Spec-decode correctness gate is stronger than the usual riddle: speculative
  decoding is exact by construction, so the drafter arm's greedy output must be
  TEXTUALLY IDENTICAL to control; any divergence means something is broken —
  stop and report rather than timing it.
- Acceptance stats come from the server log (grep the per-request draft/drafter
  accept lines) — have children report per-level accepted-per-draft averages;
  claimed multipliers don't transfer across hardware or prompt styles. Expect the
  multiplier to be real at single-stream and decay with batch: block-parallel
  drafters hold a full verification-state copy per branch slot per session
  (hundreds of MB per slot for a block-16 drafter), so on small-VRAM boxes that
  state memory — not acceptance — becomes the batch ceiling even when
  acceptance stays very high.

## Adjacent skills

`running-llama-cpp-benchmarks` covers llama.cpp end-to-end benchmarks on remote
servers (the baseline ladders this class of work compares against). `simplify-code`
is the analogous parallel-fan-out pattern for code cleanup.
