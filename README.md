# llm-engine-qwen-optimization

Production vLLM + LMCache patches and an **agent-run optimization playbook** for hybrid GDN/Mamba models with speculative decoding.

Built and measured on one rig (Qwen3.8-27B + DFlash2 on 2× RTX 3090), structured around [`AGENTS.md`](AGENTS.md) and modular [`skills/`](skills/) so **your coding agent can profile, port, and validate the same workflow on your own hardware**—no guesswork, no unverified speedups.

![Decode step time per stage, 25.1 to 15.8 ms](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/step_time_by_stage_20261128.svg)

## Measured results (2× RTX 3090, Qwen3.8-27B AWQ-INT4 + DFlash2)

Every number below is measured on our rig with correctness validation (greedy identity, top-20 decode logit KL against a measured noise floor, or bitwise GPU KV checksums). Ranges over means; full setup in [`qwen3.8-27b/README.md`](qwen3.8-27b/README.md) and [`results`](qwen3.8-27b/results/README.md). The decode rows compare patch set v2 with the unpatched vLLM 0.33.0 wheel on the same day and hardware (2026-11-28, Ryzen 9 5900X, GPUs at a 300 W limit).

| Metric | Before | After | What drove it |
|---|---|---|---|
| **Agent-loop TTFT** (29.5K-token turns, fixed system prompt & tools) | p50 **796 ms** / p90 **1,247 ms** | p50 **230 ms** / p90 **538 ms** | **E031**: 64-token prefix hits inside 1,600-token hybrid blocks + CoW shared-page copy fix |
| **Decode step** (1 request, greedy, short prompt) | **25.11–26.03 ms** (0.33.0, no patches) | **15.81–15.84 ms** (patch set v2) | v1: **E003** software FP8 KV in Triton (removes the drafter's host sync), **E005**, **E006a/b/c** small-M GEMM, PCIe IPC all-reduce → 18.25–18.29 ms; **E042–E047** drafter attention and lm_head, GDN and embedding fast paths → 16.78–16.89 ms; **E052** attention plan without the per-step GPU wait, **E053** whole-column Marlin launch → 15.81–15.84 ms |
| **Decode step at 16K / 64K / 128K context** | **26.0 / 27.9 / 29.1 ms** | **16.6 / 18.1 / 20.1 ms** | Same series |
| **Decode tok/s per stream** ([typev2 suite](skills/measurement/references/typev2-method.md), 6 prompt types) | 0.33.0, no patches | **+57–65%** (1 stream), **+29–44%** (4 streams) | Full series v2; at 1 stream numeric 312 → 507, code 269 → 434 tok/s |
| **First token after a prefix hit** (50 new tokens on a 16K / 64K / 128K context) | **166 / 940 / 562 ms** | **83 / 106 / 197 ms** | **E031** 64-token hits (unpatched hits end on a 1,600-token block) + **E047** short-prefill kernel |
| **GPU KV cache pool** (vLLM 0.33.0) | **393,229** tokens | **466,666** tokens (**+18.7%**; 486,666 with v1) | **E005**: `VLLM_KV_GROUP_SIZE=16` removes the padding for 5 drafter layers; **E044**'s drafter lm_head copy takes 18,667 tokens back |
| **LMCache L2 disk use** | 11.30 GB (test workload) | 6.39 GB (**−43%**) | **E014**: store GDN & drafter states only at checkpoints (`K=4`) |
| **LMCache lookup latency** (4 parallel agent chains) | **396.2 ms** (TTFT p90 **5.5 s**) | **30.7 ms** (TTFT p90 **4.1 s**) | **E033**: skip loading/locking locally held chunks + 5 ms lookup wait budget |
| **LMCache L1 pressure** (1 GB L1 stress, 4 chains) | Hits dropped to 0 twice | **0 drops to 0** (shortens hit to earlier checkpoint) | **E034**: synchronous eviction on allocation failure + reserve fallback |

v2 output is not bitwise identical to v1: top-20 decode logit KL 4.4e-4 to 4.7e-4, top-1 agreement 99.5%. Its costs and open items are in the notes repo, with the 2026-11-07 charts (27.6 → 19.3 ms; 0.28.0 vs 0.33.0), which were measured on the previous hardware (Ryzen 5 5600, GPUs at 250 W).

![Decode tok/s per stream, vLLM 0.33.0 without patches vs 0.33.0 with patches](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/typev2_toks_033_nopatch_vs_v2_20261128.svg)

Full benchmark tables, hardware comparisons, and failure modes live in [vllm-hybrid-mamba-notes](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes).

## Use it with your coding agent

This repo is designed to be operated by a coding agent. Clone it and point yours at [`AGENTS.md`](AGENTS.md):

```text
Read AGENTS.md and port this to my machine.
```

Before touching anything, [`AGENTS.md`](AGENTS.md) instructs your agent to:
1. Inventory your GPUs, interconnect, model layout, and engine version, and tell you which patches apply, which constants need re-deriving, and which patches to skip.
2. Brief you on its plan and ask before running benchmarks or restarting services.
3. Work only in a separate `venv` / copy, apply zero-fuzz diffs, stop on `CONFLICT`, and validate both speed and numerics before declaring a change done.

## Why read this even if you don't own 2× RTX 3090

Even if your GPU, model, or engine version differs completely, most of the value here transfers:

- **A repeatable engine-optimization workflow** ([`optimization-method`](skills/optimization-method/SKILL.md) & [`port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md)): top-down profiling from HTTP request to GPU link, hypothesis cards, switch-gated patches, and constant re-derivation rules ([`derive-constants.md`](skills/port-to-your-hardware/references/derive-constants.md)).
- **Standalone measurement & correctness tools** ([`skills/measurement`](skills/measurement/SKILL.md)):
  - [`step_probe.py`](skills/measurement/scripts/step_probe.py) — decode step time and acceptance from vLLM `/metrics`.
  - [`logit_diff.py`](skills/measurement/scripts/logit_diff.py) — relative top-20 decode logit KL against a same-build concurrency noise floor (stdlib only).
  - [`typev2_bench.py`](skills/measurement/scripts/typev2_bench.py) — six-type throughput suite (stdlib only).
- **Real upstream bugs and profiling traps we hit the hard way** ([`traps.md`](skills/measurement/references/traps.md), [`results`](qwen3.8-27b/results/README.md)):
  - **Silent KV corruption on hybrid CoW copy (E031)**: vLLM 0.33.0's `copy_kv_cache_blocks_inplace` de-duplicated per-layer views by `(device, data_ptr())` alone, skipping attention/drafter KV views that share a start address with a GDN state view and reading partly zeroed KV (KL `1.2e-2` before the fix; bitwise-identical exact resume after).
  - **`torch.compile` silently killing a "passing" kernel (E006a → E006c)**: a Triton GEMM passed its GPU unit test, yet `torch.compile` froze `x.shape[0] <= 16` at trace time so the compiled graph never called it—caught only by checking `nsys` kernel names; fixed by moving dispatch into a custom op, and noting that 0.33's AOT compile cache ignores environment variables.
  - **Profiler distortion (E020, E026)**: `nsys --cuda-graph-trace=node` inflated the CUDA graph launch call from **58 µs** to **954 µs** (and stretched a 0.28 spec step from 27.6 to 35.7 ms).
  - **Dead ends kept with numbers**: drafter vocabulary subsets, TritonW4A16 (2.4× slower), Marlin W4A8 on asymmetric INT4 weights, `schedutil` governor variance, and more.

## What's inside

| Path | Contents |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Entry point, guardrails, routes, and factual writing rules for coding agents |
| [`qwen3.8-27b/vllm/v0.33.0/`](qwen3.8-27b/vllm/v0.33.0/README.md) | 14 zero-fuzz vLLM 0.33.0 patches: v1 (`E003`, `E005`, `E006a/b/c`, `E031`) and v2 (`E042`–`E047`, `E052`, `E053` with the source of its extension library) + per-patch cards |
| [`qwen3.8-27b/lmcache/v0.5.6/`](qwen3.8-27b/lmcache/v0.5.6/README.md) | 4 LMCache 0.5.6 patches (`E014`, `E030`, `E033`, `E034`) + bitwise `kv_probe` test patch |
| [`qwen3.8-27b/vllm/v0.28.0/`](qwen3.8-27b/vllm/v0.28.0/README.md) | Earlier vLLM 0.28.0 `E003` patch (superseded by 0.33.0) |
| [`qwen3.8-27b/results/`](qwen3.8-27b/results/README.md) | Every experiment (adopted, dead, blocked, open) + full [`step-anatomy.md`](qwen3.8-27b/results/step-anatomy.md) |
| [`scripts/`](scripts/) | `apply.sh` (scratch-verified zero-fuzz patcher) and `check-upstream.sh` |
| [`skills/`](skills/) | Agent skills: `apply-patch-set`, `port-to-your-hardware`, `optimization-method`, `measurement`, `engine-internals` |

## Scope & support policy

One model on one rig. The patches make no attempt at generality; other GPUs, models, quantizations, and engine versions are untested and unsupported—hand the repo to your coding agent and let it derive what fits your machine via [`skills/port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md).

Patches were co-authored with coding agents (Claude, Codex, Grok, Gemini; credited per card) and reviewed, tested, and measured in production by us.

Apache-2.0, the license of vLLM and LMCache.
