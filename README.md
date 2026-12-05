# llm-engine-qwen-optimization

Production vLLM + LMCache patches and an **agent-run optimization playbook** for hybrid GDN/Mamba models with speculative decoding.

Built and measured on one rig (2× RTX 3090): Qwen3.8-27B + DFlash2, and since 2026-12-05 Qwen4-35B-A3B (MoE) + MTP. Structured around [`AGENTS.md`](AGENTS.md) and modular [`skills/`](skills/) so **your coding agent can profile, port, and validate the same workflow on your own hardware**—no guesswork, no unverified speedups.

![Decode step time per stage, 25.1 to 15.8 ms](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/step_time_by_stage_20261128.svg)

## Measured results (2× RTX 3090, Qwen3.8-27B AWQ-INT4 + DFlash2)

Every number below is measured on our rig with correctness validation (greedy identity, top-20 decode logit KL against a measured noise floor, or bitwise GPU KV checksums). Ranges over means; full setup in [`qwen3.8-27b/README.md`](qwen3.8-27b/README.md) and [`results`](qwen3.8-27b/results/README.md). The decode rows compare patch set v2 with the unpatched vLLM 0.33.0 wheel on the same day and hardware (2026-11-28, Ryzen 9 5900X, GPU0/1 at a 300 W limit).

The chart's 25.1 ms and 15.8 ms are the fastest run of each end stage (minimum wall step time, shown to 0.1 ms). A range such as 25.11–26.03 ms is the minimum and maximum of the runs named with it. The median of the six short-prompt runs is 25.42 ms unpatched, 18.27 ms for v1, and 15.83 ms for v2. Decode tok/s per stream and aggregate tok/s of the batch are different metrics; both are named in the table.

| Metric | Before | After | What drove it |
|---|---|---|---|
| **Agent-loop TTFT** (29.5K-token turns, fixed system prompt & tools) | p50 **796 ms** / p90 **1,247 ms** | p50 **230 ms** / p90 **538 ms** | **E031**: 64-token prefix hits inside 1,600-token hybrid blocks + CoW shared-page copy fix |
| **Decode step** (1 request, greedy, short prompt; min–max of wall step time) | **25.11–26.03 ms** (0.33.0, no patches, 6 runs) | **15.81–15.84 ms** (patch set v2, 6 runs) | v1 (E003, E005, E006a/b/c, E031, PCIe IPC all-reduce), first arm, 6 runs: 18.25–18.29 ms (repeat arm the same window 18.25–18.31 ms); **E042–E047** plus the Triton GDN decode kernel, 3 runs in an earlier window the same day: 16.78–16.89 ms (that window's v1 was 18.33–18.36 ms and its v2 15.80–15.82 ms); **E052** and **E053** → 15.81–15.84 ms |
| **Decode step at 16K / 64K / 128K context** | **26.0 / 27.9 / 29.1 ms** | **16.6 / 18.1 / 20.1 ms** | Same series |
| **Decode tok/s per stream** ([typev2 suite](skills/measurement/references/typev2-method.md), 6 prompt types, mean of 2 repeats) | 0.33.0, no patches | **+57–65%** (1 stream), **+29–44%** (4 streams) | Per stream, not the batch total. At 1 stream, numeric 312 → 507 and code 269 → 434 tok/s. Aggregate tok/s of the 4-stream batch, time to first token included: **+18–41%** (numeric 847 → 1,088, code 571 → 670, prose 214 → 286, mixed 324 → 420, realjob 187 → 252, chitchat 144 → 203) |
| **First token after a prefix hit** (50 new tokens on a 16K / 64K / 128K context) | **166 / 940 / 562 ms** | **83 / 106 / 197 ms** (v1: 127 / 114 / 223 ms) | **E031** 64-token hits. Unpatched hits end on a 1,600-token block, so 262 / 1,469 / 408 tokens are computed again. **E047** is the short-prefill kernel |
| **GPU KV cache pool** (vLLM 0.33.0, start-log tokens) | **393,229** tokens | **466,666** tokens (**+18.7%** = (466,666 − 393,229) / 393,229; v1 reads 486,666) | **E005**: `VLLM_KV_GROUP_SIZE=16` removes the padding for 5 drafter layers. v1 → v2 is 20,000 tokens. E044's own A/B read 489,333 → 470,666 (−18,667); the other switches were not split out |
| **LMCache L2 disk use** | 11.30 GB (test workload) | 6.39 GB (**−43%**) | **E014**: store GDN & drafter states only at checkpoints (`K=4`) |
| **LMCache lookup latency** (4 parallel agent chains) | **396.2 ms** (TTFT p90 **5.5 s**) | **30.7 ms** (TTFT p90 **4.1 s**) | **E033**: skip loading/locking locally held chunks + 5 ms lookup wait budget |
| **LMCache L1 pressure** (1 GB L1 stress, 4 chains) | Hits dropped to 0 twice | **0 drops to 0** (shortens hit to earlier checkpoint) | **E034**: synchronous eviction on allocation failure + reserve fallback |
| **Failed or aborted LMCache load** (fault-injected test instance, 2026-12-02) | Engine died at the 1st failed load and at the 2nd aborted load (scheduler assert) | **0 deaths** in 6 failed and 80 aborted loads | **E062**: backport of upstream LMCache #5938 (delay the block free only for requests that stored) |

v2 output is not bitwise identical to v1: top-20 decode logit KL 4.71e-4 over 1,125 greedy tokens (top-1 agreement 99.56%, test instance) and 4.42e-4 over 915 tokens (99.45%, live instance). Open items are in the notes repo: one 62K × 4 second round recomputed a prompt, 4-stream cold prefill at 1K–16K is slower per request, E041 is not in v2, kv_probe was not run on v2, and more than 4 concurrent requests and preemption were not measured. The 2026-11-07 charts (fastest run 27.6 → 19.3 ms; 0.28.0 vs 0.33.0 per stream) were measured on the previous hardware (Ryzen 5 5600, GPUs at 250 W).

![Decode tok/s per stream, vLLM 0.33.0 without patches vs 0.33.0 with patches](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/typev2_toks_033_nopatch_vs_v2_20261128.svg)

Full benchmark tables, hardware comparisons, and failure modes live in [vllm-hybrid-mamba-notes](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes).

## Measured results (2× RTX 3090, Qwen4-35B-A3B W4A16 + MTP 2, 2026-12-05)

Our production model since 2026-12-05. 25 vLLM patches on PR #71659 (no vLLM release had Qwen4 yet) and 4 LMCache patches on top of the 27B set. Every number is recounted from the raw run files; one run per level unless stated. Full setup in [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md), tables in [`results`](qwen4-35b-a3b/results/README.md).

| Metric | Before | After | What drove it |
|---|---|---|---|
| **Aggregate tok/s at 1 / 2 / 4 / 8 requests** | **125.1 / 222.3 / 387.1 / 630.7** (PR tree, MTP off); 173.1 / 293.1 / 523.7 / 779.4 (third-party settings, MTP 1) | **282.0 / 457.8 / 741.4 / 1,130.3** | MTP 2, PCIe IPC all-reduce, PLE rows read from NVMe off the critical path (**E066**, **E072**, **E080**), skinny-M BF16 GEMM (**E067**, **E071**), fused MoE kernels (**E070**, **E074**, **E081**) |
| **Decode step, 1 request** (decode only, MTP 1 → MTP 2) | **9.66 ms** (PR tree, all switches off, MTP 1) | **7.49 ms** (1.17 accepted draft tokens per step) | Same series; per-stage ladder in the results |
| **Short agent turn** (+50 / +200 tokens on a 128K cached history, LMCache on) | **121 / 295 ms** | **62–67 / 69–73 ms** | **E083** (lookup gate, in-block turn, tokenizer memo) + prefill CUDA graph list |
| **Concurrent LMCache restores** (6 agents × 140K tokens, 36 restores) | **2 of 36 failed** | **0 of 36** | **E085** relock below the E033 floor + `kv_load_failure_policy: recompute` |
| **KV pool** at a 262,144-token context limit | – | **597,328 tokens** (BF16 KV) | start-log reading of the production config |

On this MoE model the same request sent alone three times to one server never gave bit-identical logits (0 of 560 prompt positions); our E069 test switch makes them identical at an 18–23% speed cost. Quality checks therefore use a rerun floor measured the same way (FP8 vs BF16 PLE table: inside the floor).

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
| [`qwen3.8-27b/vllm/v0.33.0/`](qwen3.8-27b/vllm/v0.33.0/README.md) | 15 zero-fuzz vLLM 0.33.0 patches: v1 (`E003`, `E005`, `E006a/b/c`, `E031`), v2 (`E042`–`E047`, `E052`, `E053` with the source of its extension library) and `E058` + per-patch cards |
| [`qwen3.8-27b/lmcache/v0.5.6/`](qwen3.8-27b/lmcache/v0.5.6/README.md) | 5 LMCache 0.5.6 patches (`E014`, `E030`, `E033`, `E034`, `E062`) + bitwise `kv_probe` test patch |
| [`qwen3.8-27b/vllm/v0.28.0/`](qwen3.8-27b/vllm/v0.28.0/README.md) | Earlier vLLM 0.28.0 `E003` patch (superseded by 0.33.0) |
| [`qwen3.8-27b/results/`](qwen3.8-27b/results/README.md) | Every experiment (adopted, dead, blocked, open) + full [`step-anatomy.md`](qwen3.8-27b/results/step-anatomy.md) |
| [`qwen4-35b-a3b/vllm/pr71659-23ead69/`](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md) | 25 zero-fuzz patches on vLLM PR #71659 head 23ead69 for Qwen4-35B-A3B + per-patch cards |
| [`qwen4-35b-a3b/lmcache/v0.5.6/`](qwen4-35b-a3b/lmcache/v0.5.6/README.md) | The 27B LMCache set by relative path + `E041`, `E078`, `E084`, `E085` |
| [`qwen4-35b-a3b/results/`](qwen4-35b-a3b/results/README.md) | Speed vs baselines, step ladder, typev2 vs the 27B, PLE table FP8 vs BF16, MoE noise floor, agent turns, LMCache failures |
| [`scripts/`](scripts/) | `apply.sh` (scratch-verified zero-fuzz patcher) and `check-upstream.sh` |
| [`skills/`](skills/) | Agent skills: `apply-patch-set`, `port-to-your-hardware`, `optimization-method`, `measurement`, `engine-internals` |

## Scope & support policy

One rig, one folder per model. The patches make no attempt at generality; other GPUs, models, quantizations, and engine versions are untested and unsupported—hand the repo to your coding agent and let it derive what fits your machine via [`skills/port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md).

Patches were co-authored with coding agents (Claude, Codex, Grok, Gemini; credited per card) and reviewed, tested, and measured in production by us.

Apache-2.0, the license of vLLM and LMCache.
