# llm-engine-qwen-optimization

vLLM + LMCache patches, and a playbook your coding agent can run, for serving Qwen hybrid models (Gated DeltaNet + attention) with speculative decoding. Everything was built and measured on one rig: 2× RTX 3090, PCIe.

**In production: Qwen4-35B-A3B** (MoE, W4A16, MTP 2), since 2026-12-05. It replaced Qwen3.8-27B (AWQ-INT4 + DFlash2), whose patch set and results stay here. Each model has its own folder. [`AGENTS.md`](AGENTS.md) and [`skills/`](skills/) carry the method to other hardware.

![Qwen4-35B-A3B on 2x RTX 3090: upstream vs our patches, tok/s at 1-8 requests](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/qwen4_35b_toks_upstream_vs_patches_20261205.svg)

## Qwen4-35B-A3B (production since 2026-12-05)

The stack has two parts:
- 25 vLLM patches on PR #71659 head 23ead69. No vLLM release supported Qwen4 at the time.
- LMCache 0.5.6 with 4 new patches on top of the 27B set.

Every number below was recounted from the raw run files, with one run per level unless stated otherwise. The full setup is in [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md) and every table in [`results`](qwen4-35b-a3b/results/README.md).

| Metric | Before | After | What drove it |
|---|---|---|---|
| **Aggregate tok/s, 1 / 2 / 4 / 8 requests** | **125.1 / 222.3 / 387.1 / 630.7** (PR tree, MTP off). With third-party settings and MTP 1: 173.1 / 293.1 / 523.7 / 779.4 | **282.0 / 457.8 / 741.4 / 1,130.3** | MTP 2; PCIe IPC all-reduce; PLE rows read from NVMe off the critical path (**E066**, **E072**, **E080**); skinny-M BF16 GEMM (**E067**, **E071**); fused MoE kernels (**E070**, **E074**, **E081**) |
| **Decode step, 1 request** | **9.66 ms** (PR tree, MTP 1) | **7.49 ms** (MTP 2, 1.17 accepted draft tokens per step) | The same series; the per-stage ladder is in the results |
| **Decode tok/s per stream vs the 27B** ([typev2](skills/measurement/references/typev2-method.md), 1 stream) | 27B: prose 130, chitchat 106, mixed 165, realjob 282, code 434, numeric 507 | 35B: 260, 238, 300, 292, 335, 329 | MTP 2 stays even across prompt types. The 27B's DFlash2 drafter peaks on predictable text such as numbers and code |
| **Short agent turn** (+50 / +200 tokens on a 128K cached history) | **121 / 295 ms** | **62–67 / 69–73 ms** | **E083**: lookup gate, in-block turn, tokenizer memo; plus the prefill CUDA graph list |
| **Concurrent LMCache restores** (6 agents × 140K tokens, 36 restores) | **2 of 36 failed** | **0 of 36** | **E085**: relock below the E033 floor, plus `kv_load_failure_policy: recompute` |
| **KV pool**, 262,144-token context limit | – | **597,328 tokens** (BF16 KV) | Start-log reading of the production config |

Two findings matter beyond this model:

- **The 20 GB PLE table does not have to sit in RAM.** Rows are read from NVMe while layer 0 computes (E066, E072). This runs at the speed of the upstream pinned-RAM path, including runs started with the page cache dropped.
- **MoE runs do not repeat bit for bit.** The same request sent alone three times to one server gave 0 of 560 prompt positions with identical logits. Our E069 test switch makes them identical, at an 18–23% speed cost. Quality checks therefore compare against a rerun floor measured the same way. The FP8 PLE table vs the official BF16 table falls inside that floor, so production uses FP8.

## Qwen3.8-27B (production until 2026-12-05)

![Decode step time per stage, 25.1 to 15.8 ms](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/step_time_by_stage_20261128.svg)

How the comparison was set up:
- 15 vLLM 0.33.0 patches (sets v1 and v2) and 5 LMCache patches.
- "Before" is the unpatched vLLM 0.33.0 wheel, measured the same day on the same hardware (2026-11-28, Ryzen 9 5900X, 300 W GPU limit).
- Ranges are the min–max of the named runs.
- Full setup in [`qwen3.8-27b/README.md`](qwen3.8-27b/README.md), every experiment in [`results`](qwen3.8-27b/results/README.md).

| Metric | Before | After | What drove it |
|---|---|---|---|
| **Agent-loop TTFT** (29.5K-token turns, fixed system prompt and tools) | p50 **796 ms** / p90 **1,247 ms** | p50 **230 ms** / p90 **538 ms** | **E031**: 64-token prefix hits inside 1,600-token hybrid blocks, plus the CoW shared-page copy fix |
| **Decode step**, 1 request, greedy, short prompt | **25.11–26.03 ms** (6 runs) | **15.81–15.84 ms** (6 runs) | v1: E003, E005, E006a/b/c, E031, PCIe IPC all-reduce (18.25–18.31 ms). v2: **E042–E047**, the Triton GDN decode kernel, **E052**, **E053** |
| **Decode step at 16K / 64K / 128K context** | **26.0 / 27.9 / 29.1 ms** | **16.6 / 18.1 / 20.1 ms** | The same series |
| **Decode tok/s per stream** ([typev2](skills/measurement/references/typev2-method.md), 6 prompt types) | 0.33.0, no patches | **+57–65%** at 1 stream, **+29–44%** at 4 streams | Example at 1 stream: numeric 312 → 507, code 269 → 434 tok/s |
| **First token after a prefix hit** (+50 tokens on 16K / 64K / 128K) | **166 / 940 / 562 ms** | **83 / 106 / 197 ms** | **E031** 64-token hits; **E047** short-prefill kernel |
| **GPU KV pool** | **393,229** tokens | **466,666** tokens (+18.7%) | **E005**: `VLLM_KV_GROUP_SIZE=16` removes the padding for 5 drafter layers |
| **LMCache L2 disk use** (test workload) | 11.30 GB | 6.39 GB (−43%) | **E014**: GDN and drafter states stored only at checkpoints (`K=4`) |
| **LMCache lookup latency** (4 parallel agent chains) | **396.2 ms** | **30.7 ms** | **E033**: skip locally held chunks, 5 ms lookup wait budget |
| **LMCache L1 under pressure** (1 GB L1, 4 chains) | hits dropped to 0 twice | no drops | **E034**: synchronous eviction on allocation failure, reserve fallback |
| **Failed or aborted LMCache load** (fault injection, 2026-12-02) | the engine died at the 1st failed or 2nd aborted load | 0 deaths in 6 failed and 80 aborted loads | **E062**: backport of upstream LMCache #5938 |

The output of v2 is not bitwise identical to v1: top-20 decode logit KL is 4.4–4.7e-4, with 99.45–99.56% top-1 agreement. Open items, the older 0.28-era charts and the hardware comparisons are in [vllm-hybrid-mamba-notes](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes).

## Use it with your coding agent

Clone the repo and point your agent at [`AGENTS.md`](AGENTS.md):

```text
Read AGENTS.md and port this to my machine.
```

[`AGENTS.md`](AGENTS.md) tells the agent to do three things first:
1. Take an inventory of your GPUs, interconnect, model layout and engine version. Then tell you which patches apply, which constants need re-deriving, and which patches to skip.
2. Brief you on its plan, and ask before it runs benchmarks or restarts services.
3. Work only in a separate venv or copy, apply zero-fuzz diffs, stop on `CONFLICT`, and validate both speed and numerics before it calls a change done.

## Worth reading on other hardware

- **The method.** Two skills cover it: [`optimization-method`](skills/optimization-method/SKILL.md) and [`port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md). The workflow is:
  - top-down profiling from the HTTP request to the GPU link;
  - hypothesis cards;
  - patches gated by a switch;
  - rules for re-deriving constants ([`derive-constants.md`](skills/port-to-your-hardware/references/derive-constants.md)).
- **Measurement tools** ([`skills/measurement`](skills/measurement/SKILL.md)):
  - [`step_probe.py`](skills/measurement/scripts/step_probe.py): step time and acceptance, from vLLM `/metrics`.
  - [`logit_diff.py`](skills/measurement/scripts/logit_diff.py): top-20 logit KL against a noise floor from the same build.
  - [`typev2_bench.py`](skills/measurement/scripts/typev2_bench.py): a throughput suite over six prompt types.
- **Traps we hit**, recorded in [`traps.md`](skills/measurement/references/traps.md) and the results pages:
  - **Silent KV corruption on hybrid CoW copy (E031).** vLLM 0.33.0 de-duplicated per-layer KV views by `(device, data_ptr())` alone. Attention and drafter views that share a start address with a GDN state were skipped, and those layers read partly zeroed KV. KL was 1.2e-2 before the fix; after it, resume is bitwise exact.
  - **`torch.compile` hiding a kernel that passed its test (E006a → E006c).** The trace froze `x.shape[0] <= 16`, so the compiled graph never called the Triton GEMM. Only the kernel names in `nsys` showed it.
  - **Profiler distortion (E020, E026).** `nsys --cuda-graph-trace=node` inflated a CUDA graph launch from 58 µs to 954 µs.
  - **MoE nondeterminism** (above) and **dead ends, kept with their numbers**: drafter vocabulary subsets, TritonW4A16, Marlin W4A8 on asymmetric INT4, and more.

## What's inside

| Path | Contents |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Entry point for coding agents: guardrails, routes, writing rules |
| [`qwen4-35b-a3b/vllm/pr71659-23ead69/`](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md) | 25 zero-fuzz patches on vLLM PR #71659 head 23ead69, with per-patch cards |
| [`qwen4-35b-a3b/lmcache/v0.5.6/`](qwen4-35b-a3b/lmcache/v0.5.6/README.md) | The 27B LMCache set (by relative path) + `E041`, `E078`, `E084`, `E085` |
| [`qwen4-35b-a3b/results/`](qwen4-35b-a3b/results/README.md) | Baselines, step ladder, typev2 vs the 27B, PLE FP8 vs BF16 and NVMe vs RAM, MoE noise, agent turns, LMCache restores |
| [`qwen3.8-27b/vllm/v0.33.0/`](qwen3.8-27b/vllm/v0.33.0/README.md) | 15 zero-fuzz vLLM 0.33.0 patches: v1 (`E003`, `E005`, `E006a/b/c`, `E031`), v2 (`E042`–`E047`, `E052`, `E053`), `E058`; per-patch cards |
| [`qwen3.8-27b/lmcache/v0.5.6/`](qwen3.8-27b/lmcache/v0.5.6/README.md) | 5 LMCache 0.5.6 patches (`E014`, `E030`, `E033`, `E034`, `E062`) + the bitwise `kv_probe` test patch |
| [`qwen3.8-27b/vllm/v0.28.0/`](qwen3.8-27b/vllm/v0.28.0/README.md) | The earlier vLLM 0.28.0 `E003` patch, superseded by 0.33.0 |
| [`qwen3.8-27b/results/`](qwen3.8-27b/results/README.md) | Every 27B experiment (adopted, dead, blocked, open) + [`step-anatomy.md`](qwen3.8-27b/results/step-anatomy.md) |
| [`scripts/`](scripts/) | `apply.sh` (zero-fuzz patcher, checked on a scratch copy) and `check-upstream.sh` |
| [`skills/`](skills/) | Agent skills: `apply-patch-set`, `port-to-your-hardware`, `optimization-method`, `measurement`, `engine-internals` |

## Scope

One rig, one folder per model. The patches do not try to be general. Other GPUs, models, quantizations and engine versions are untested and unsupported: hand the repo to your coding agent and let it work out what fits your machine with [`skills/port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md).

The patches were co-authored with coding agents (Claude, Codex, Grok, Gemini; credited per card), then reviewed, tested and measured in production by us.

Apache-2.0, the license of vLLM and LMCache.
