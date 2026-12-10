# llm-engine-qwen-optimization

vLLM and LMCache patches—plus a coding-agent playbook—for serving hybrid Qwen models (Gated DeltaNet + attention) with speculative decoding on **2× RTX 3090 (PCIe peer-to-peer through a switch, no NVLink)**.

> **Live in production (since 2026-12-05; v2 since 2026-12-11):** **Qwen4-35B-A3B** (MoE, W4A16 experts + FP8 PLE on NVMe, MTP with 4 probabilistic drafts at 1–2 requests and 2 from 3 up). It replaced **Qwen3.8-27B** (AWQ-INT4 + DFlash2), whose patch set and results remain below.

[Qwen4-35B-A3B](#qwen4-35b-a3b) · [Other builds](#other-builds) · [Use with your coding agent](#use-it-with-your-coding-agent) · [Key findings & traps](#key-findings--traps) · [Previous stack (27B)](#previous-stack-qwen38-27b) · [Repo map](#whats-inside)

---

## Qwen4-35B-A3B

43 zero-fuzz vLLM patches on PR #71659 (`23ead69`, before any release supported Qwen4; 25, the E091 build fix of 2026-12-05, the E059 uncensored switch of 2026-12-06 and the 16 v2 patches of 2026-12-11, E100–E106) + 4 new LMCache 0.5.6 patches stacked on the 27B set. Full setup in [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md); complete tables in [`qwen4-35b-a3b/results/`](qwen4-35b-a3b/results/README.md).

![Qwen4-35B-A3B on 2x RTX 3090: upstream vs our patches, tok/s at 1-8 requests](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/qwen4_35b_toks_upstream_vs_patches_20261205.svg)

### v2 against v1 (2026-12-11, same window)

v2 (production since 2026-12-11) against v1 (production 2026-12-05 to 12-11), one run each:

- **Our own traffic, sampled replay at 1 request** (41 agent requests at their own sampling settings): **387.9 vs 339.7 decode tok/s (+14.2%)**; step 8.24 vs 8.56 ms, accepted draft tokens per step 2.211 vs 1.919.
- **typev2 at temperature 0** (aggregate, 1 / 4 / 8 streams): numeric +29% / +7% / +10%, code +17% / +8% / +7%, prose +1% to +4%, mixed −1% to +5%; chitchat −9% to −12% and realjob −6% to +5%, two types whose cells moved up to about 30% between repeat runs in other windows.
- **Long prompts at 1 request** (16K–254K tokens, 1K–8K output): decode faster in 11 of 12 cells (+1.5% to +23%).

The temperature-0 sweep of the 2026-12-05 method (six bench prompts, aggregate tok/s) undersells v2: its probabilistic drafts lose about 10% on temperature-0 requests ([E105g card](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md)).

| Requests | v1 | v2 | v2 / v1 |
|---:|---:|---:|---:|
| **1** | 322.3 tok/s | 340.1 tok/s | 1.06× |
| **2** | 488.5 tok/s | 481.0 tok/s | 0.98× |
| **4** | 781.1 tok/s | 817.5 tok/s | 1.05× |
| **8** | 1,171.2 tok/s | 1,171.2 tok/s | 1.00× |

KV pool of the production engine: 561,182 tokens on v2 (584,403 on v1).

What v2 changed, lever by lever (all lossless by construction): [results](qwen4-35b-a3b/results/README.md#v2-against-v1-2026-12-11-one-window).

### Throughput (2026-12-05, same window, one run per level)

| Requests | No patches<br>*(MTP off)* | Third-party<br>*(MTP 1)* | Our stack<br>*(MTP 2)* | vs no patches | vs third-party |
|---:|---:|---:|---:|---:|---:|
| **1** | 125.1 tok/s | 173.1 tok/s | **282.0 tok/s** | **2.25×** | **1.63×** |
| **2** | 222.3 tok/s | 293.1 tok/s | **457.8 tok/s** | **2.06×** | **1.56×** |
| **4** | 387.1 tok/s | 523.7 tok/s | **741.4 tok/s** | **1.92×** | **1.42×** |
| **8** | 630.7 tok/s | 779.4 tok/s | **1,130.3 tok/s** | **1.79×** | **1.45×** |

### Latency, long context, and reliability

| Metric | Before | After | Main drivers |
|---|---|---|---|
| **Decode step**<br>*(1 request)* | 9.66 ms<br>*(PR tree, MTP 1)* | **7.49 ms**<br>*(MTP 2, 1.17 acc/step)* | • PCIe IPC all-reduce<br>• Async NVMe PLE overlap (E066, E072, E080)<br>• Small-M BF16 GEMM (E067, E071)<br>• Fused MoE kernels (E070, E074, E081) |
| **Short agent turn TTFT**<br>*(128K cached history)* | +50 tok: 121 ms<br>+200 tok: 295 ms | **+50 tok: 62–67 ms**<br>**+200 tok: 69–73 ms** | • Lookup gate, in-block turn, tokenizer memo (E083)<br>• Prefill CUDA graph list |
| **Concurrent LMCache restores**<br>*(6 agents × 140K, 36 restores)* | 2 of 36 failed | **0 of 36 failed** | • Retrieve relock (E085)<br>• `kv_load_failure_policy: recompute` |
| **KV pool**<br>*(262,144 max context)* | — | **597,328 tokens**<br>*(BF16 KV)* | Start-log reading of the production config |

Every number above was recounted from the raw run files.

<details>
<summary><strong>Step-time breakdown (9.7 → 7.5 ms) &amp; 35B vs 27B by prompt type (typev2)</strong></summary>

![Qwen4-35B-A3B decode step time per patch stage, 9.7 to 7.5 ms](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/qwen4_35b_step_time_by_stage_20261205.svg)

Per-stream decode tok/s at 1 stream on the [`typev2`](skills/measurement/references/typev2-method.md) suite (2 repeats, temp 0):

| Prompt type | Qwen3.8-27B v2 (DFlash2 K=7) | Qwen4-35B-A3B (MTP 2) |
|---|---:|---:|
| **prose** | 130 | **260** |
| **chitchat** | 106 | **238** |
| **mixed** | 165 | **300** |
| **realjob** | 282 | **292** |
| **code** | **434** | 335 |
| **numeric** | **507** | 329 |

MTP 2 stays even across prompt types (238–335 tok/s). The 27B's DFlash2 drafter peaks on predictable text such as numbers and code.

</details>

### Uncensored switch (E059)

One process serves a normal and an uncensored model name: each request can remove published refusal directions from the residual stream at run time (`vllm_xargs {"meow_abl": a}`), and a llama-swap filter gives the second name its flag while stripping it from the plain name. Both direction files ship with their sources and licenses. On the 35B at a = 1.5 (2026-12-05), keyword refusal on 100 English harmful prompts fell from 90% to 1%, but chat KL(top-5) against a = 0 was 0.14 with a rerun floor of 0.017: it did not pass our own quality gate, and we serve it as a trial. On the 27B (2026-11-29), judge-rated refusal fell from 91% to 12% at a harmless-text KL of 0.0048. Cards and serving setup: [35B](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#e059-per-request-refusal-direction-removal-uncensored-mode-redone-for-qwen4), [27B](qwen3.8-27b/vllm/v0.33.0/README.md#e059-per-request-refusal-direction-removal-uncensored-mode).

---

## Other builds (quick lookup)

<a id="other-builds"></a>
Builds on similar consumer GPUs, ours and other people's. Each row links to its details below. Numbers come from each build's own page and benchmark, so compare them roughly.

| Build | GPUs | Model | Weights · KV | Drafter | 1 request | Uses patches from here |
|---|---|---|---|---|---|---|
| [This repo, live](#ob-ours-35b) | 2× 3090, PCIe, no NVLink | Qwen4-35B-A3B | W4A16 experts + FP8 PLE · BF16, 561K | MTP 4, probabilistic | 340 tok/s (temp 0) | — |
| [This repo, previous](#ob-ours-27b) | 2× 3090, PCIe, no NVLink | Qwen3.8-27B | AWQ-INT4 · FP8, 467K | DFlash2 W4A16, K=7 | 130–507 tok/s | — |
| [TheInfamousJrod 27B, 4 GPUs](#ob-jrod-27b) | 4× 3090, 2 NVLink pairs | Qwen3.8-27B | BF16 · BF16, 262K | DFlash2 Kapitsa W4A16, k=11 | 327 tok/s | yes (8 patches) |
| [TheInfamousJrod 27B, 2 GPUs](#ob-jrod-27b) | 2× 3090, 1 NVLink pair | Qwen3.8-27B | official FP8 · BF16, 131K | DFlash2 Kapitsa W4A16, k=11 | 330 tok/s | yes (8 patches) |
| [TheInfamousJrod 35B, 2 GPUs](#ob-jrod-35b) | 2× 3090, 1 NVLink pair | Qwen4-35B-A3B | NVFP4 + INT8 dense · BF16, 602K | DFlash2, k=7 | 340 tok/s | no |
| [TheInfamousJrod 35B, 4 GPUs](#ob-jrod-35b) | 4× 3090, 2 NVLink pairs, EP 4 | Qwen4-35B-A3B | NVFP4 + INT8 dense · BF16, 1.13M | DFlash2, k=7 | 334 tok/s | no |
| [TheInfamousJrod 35B, RTX 5090](#ob-jrod-35b) | 1× RTX 5090 | Qwen4-35B-A3B | NVFP4 · NVFP4 QSA, 1.12M | DFlash2, k=7 | 480 tok/s | no |

<details>
<summary>Details and sources</summary>

<a id="ob-ours-35b"></a>
**This repo, live (Qwen4-35B-A3B, v2).** Aggregate tok/s at 1 request from the temperature-0 sweep of the v2 table [above](#qwen4-35b-a3b) (2026-12-11, one run; on our sampled traffic v2 decodes 388 tok/s at 1 request), KV pool from the production engine's start log. Until 2026-12-11 this row read 597K and 282 tok/s with MTP 2 (2026-12-05, one run per level). Patch set: [`qwen4-35b-a3b/`](qwen4-35b-a3b/).

<a id="ob-ours-27b"></a>
**This repo, previous (Qwen3.8-27B).** Range over the six `typev2` prompt types at 1 stream (prose 130, numeric 507); details [below](#previous-stack-qwen38-27b). Patch set: [`qwen3.8-27b/`](qwen3.8-27b/).

<a id="ob-jrod-27b"></a>
**TheInfamousJrod, Qwen3.8-27B** ([repo](https://github.com/TheInfamousJrod/qwen38-27b-sm86-tuning), read 2026-12-06). vLLM 0.34.0rc1; 1-request numbers are LocalMaxxing `reasoning-v1` with the Kapitsa drafter quantized by their own W4A16 packer (`code-v1`: 149–154 tok/s). Their page also has a stock-vLLM 8-bit shootout on 2× 3090 (official FP8, INT8 W8A16, SmoothQuant W8A8 with MMLU-1140) and user-space NVLink collectives. They credit this repo for E006, E042, E043, E044, E045, E046, E052 and E058.

<a id="ob-jrod-35b"></a>
**TheInfamousJrod, Qwen4-35B-A3B** ([repo](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning), read 2026-12-06). Weights `RadixArk/Qwen4-35B-A3B-NVFP4` (Marlin W4A16 MoE on the 3090s) with dense layers in INT8 ("Turbo v4"); 1-request numbers are SPEED-Bench 1k at concurrency 1. Their table also covers 6× 3090 BF16, FP8 with FP8 KV, and a 1× 3090 GGUF build. These builds use their own patches, not ours.

Missing a build? Open an issue with the link.

</details>

---

## Use it with your coding agent

Clone the repo and point your agent at [`AGENTS.md`](AGENTS.md):

```text
Read AGENTS.md, what is this? is it safe?
```
```
Port this, make no mistake. 
```

[`AGENTS.md`](AGENTS.md) enforces three guardrails before touching anything:

1. **Inventory first** — inspects your GPUs, interconnect, model layout, and engine version, then lists which patches apply, which constants need re-deriving, and which patches to skip.
2. **Brief before running** — outlines the plan and asks before running benchmarks or restarting services.
3. **Isolated & verified** — works only in a separate venv or copy, applies zero-fuzz diffs, stops on `CONFLICT`, and checks both speed and numerics before calling a change done.

---

## Key findings & traps

### Findings beyond this rig

- **No NVLink does not mean no P2P.** Our GeForce RTX 3090s have no NVLink bridge and run peer-to-peer at about 26 GB/s per direction (1.35 µs) through a PCIe switch, with NVIDIA's open kernel modules plus the GeForce P2P patch. On the 35B (MTP 1, 2026-12-04), FlashInfer PCIe IPC all-reduce ran 10–15% above the P2P-off arm at 1 request and 12.5–30.7% above it at 4, 6, 12, 16 and 24 requests (54.6% at 8, where the P2P-off arm read below its own 6-request level). How, what it is worth, and the traps: [`hardware/pcie-p2p.md`](hardware/pcie-p2p.md).
- **The 20 GB PLE table does not need to sit in RAM.** Reading rows from NVMe while layer 0 computes (`E066`, `E072`) runs at the speed of the upstream pinned-RAM path, even with the page cache dropped (our rig: 12-core Ryzen 9 5900X, WD SN850X). A reader with an 8-core CPU reported pinned RAM 13–22% faster; fewer cores and other SSDs are untested here ([details](qwen4-35b-a3b/README.md#before-you-change-these-for-your-machine)).
- **MoE runs do not repeat bit for bit.** Sending the same request alone three times to one server matched in 0 of 560 prompt positions. Our `E069` test switch makes repeats identical at an 18–23% speed cost. Quality checks therefore compare against a rerun floor measured the same way; the FP8 PLE table vs the official BF16 table falls inside that floor, so production uses FP8.
- **Silent KV corruption on hybrid CoW copy (`E031`).** vLLM 0.33.0 de-duplicated per-layer KV views by `(device, data_ptr())` alone, skipping attention and drafter views that shared a start address with a GDN state (KL 1.2e-2 before the fix; bitwise exact after).
- **`torch.compile` hiding a passing kernel (`E006a → E006c`).** Tracing froze `x.shape[0] <= 16`, so the compiled graph never called the Triton GEMM. Only `nsys` kernel names revealed it.
- **Profiler distortion (`E020`, `E026`).** `nsys --cuda-graph-trace=node` inflated a CUDA graph launch from 58 µs to 954 µs.

### Reusable method & measurement tools

- **Playbooks:** [`optimization-method`](skills/optimization-method/SKILL.md) (top-down profiling, hypothesis cards, switch-gated patches) and [`port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md) (including [`derive-constants.md`](skills/port-to-your-hardware/references/derive-constants.md)).
- **Scripts ([`skills/measurement`](skills/measurement/SKILL.md)):** [`step_probe.py`](skills/measurement/scripts/step_probe.py) (step time and acceptance from `/metrics`), [`logit_diff.py`](skills/measurement/scripts/logit_diff.py) (top-20 logit KL against a same-build noise floor), [`typev2_bench.py`](skills/measurement/scripts/typev2_bench.py) (6-type throughput suite), plus [`traps.md`](skills/measurement/references/traps.md) and dead ends kept with their numbers.

---

## Previous stack: Qwen3.8-27B

Production stack until 2026-12-05 (15 vLLM 0.33.0 patches across sets v1/v2 + 5 LMCache 0.5.6 patches, compared against the unpatched vLLM 0.33.0 wheel on 2026-11-28, Ryzen 9 5900X, 300 W GPU limit). The folder now holds a 16th patch, the E059 uncensored switch (in production from 2026-11-29).

- **Decode step (1 req, greedy):** 25.11–26.03 ms → **15.81–15.84 ms** *(6 runs)*
- **Per-stream decode (`typev2`, 6 types):** **+57–65%** at 1 stream, **+29–44%** at 4 streams *(numeric 312 → 507, code 269 → 434 tok/s)*
- **Agent-loop TTFT (29.5K turns):** p50 796 → **230 ms**, p90 1,247 → **538 ms**

Full setup in [`qwen3.8-27b/README.md`](qwen3.8-27b/README.md), every experiment in [`qwen3.8-27b/results/`](qwen3.8-27b/results/README.md), and older 0.28-era charts in [vllm-hybrid-mamba-notes](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes).

<details>
<summary><strong>Full Qwen3.8-27B chart &amp; before/after table</strong></summary>

![Decode step time per stage, 25.1 to 15.8 ms](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/step_time_by_stage_20261128.svg)

Ranges are the min–max of the named runs.

| Metric | Before<br>*(0.33.0 unpatched)* | After<br>*(patch set v2)* | What drove it |
|---|---|---|---|
| **Agent-loop TTFT**<br>*(29.5K turns, fixed system & tools)* | p50 796 ms<br>p90 1,247 ms | **p50 230 ms**<br>**p90 538 ms** | **E031**: 64-token prefix hits inside 1,600-token hybrid blocks + CoW copy fix |
| **Decode step**<br>*(1 req, greedy, short prompt, 6 runs)* | 25.11–26.03 ms | **15.81–15.84 ms** | • v1: E003, E005, E006a/b/c, E031, PCIe IPC *(18.25–18.31 ms)*<br>• v2: E042–E047, Triton GDN decode, E052, E053 |
| **Decode step by context**<br>*(16K / 64K / 128K)* | 26.0 / 27.9 / 29.1 ms | **16.6 / 18.1 / 20.1 ms** | Same series |
| **Decode tok/s per stream**<br>*(typev2, 6 types)* | 0.33.0, no patches | **+57–65%** *(1 stream)*<br>**+29–44%** *(4 streams)* | e.g., 1 stream:<br>numeric 312 → 507, code 269 → 434 tok/s |
| **First token after prefix hit**<br>*(+50 tok on 16K / 64K / 128K)* | 166 / 940 / 562 ms | **83 / 106 / 197 ms** | • **E031**: 64-token hits<br>• **E047**: short-prefill kernel |
| **GPU KV pool** | 393,229 tokens | **466,666 tokens**<br>*(+18.7%)* | **E005**: VLLM_KV_GROUP_SIZE=16 removes padding for 5 drafter layers |
| **LMCache L2 disk use**<br>*(test workload)* | 11.30 GB | **6.39 GB**<br>*(−43%)* | **E014**: GDN & drafter states stored at checkpoints (K=4) |
| **LMCache lookup latency**<br>*(4 parallel agent chains)* | 396.2 ms | **30.7 ms** | **E033**: skip locally held chunks, 5 ms lookup wait budget |
| **LMCache L1 under pressure**<br>*(1 GB L1, 4 chains)* | hits dropped to 0 twice | **no drops** | **E034**: synchronous eviction on allocation failure, reserve fallback |
| **Failed / aborted LMCache load**<br>*(fault injection, 2026-12-02)* | died at 1st failed<br>or 2nd aborted | **0 deaths**<br>*(6 failed, 80 aborted)* | **E062**: backport of upstream LMCache #5938 |

v2 output is not bitwise identical to v1: top-20 decode logit KL is 4.4–4.7e-4, with 99.45–99.56% top-1 agreement.

</details>

---

## What's inside

| Path | Contents |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Entry point for coding agents: guardrails, routes, writing rules |
| [`scripts/`](scripts/) | apply.sh (zero-fuzz patcher on scratch copy first) and check-upstream.sh |
| [`skills/`](skills/) | Agent skills: apply-patch-set, port-to-your-hardware, optimization-method, measurement, engine-internals |
| [`hardware/pcie-p2p.md`](hardware/pcie-p2p.md) | PCIe P2P on GeForce RTX 3090 without NVLink: PCIe switch, open kernel modules with the P2P patch, measured gains, traps |
| [`qwen4-35b-a3b/vllm/pr71659-23ead69/`](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md) | 27 zero-fuzz patches on vLLM PR #71659 head 23ead69, with per-patch cards; E059's direction file |
| [`qwen4-35b-a3b/lmcache/v0.5.6/`](qwen4-35b-a3b/lmcache/v0.5.6/README.md) | 27B LMCache set (by relative path) + E041, E078, E084, E085 |
| [`qwen4-35b-a3b/results/`](qwen4-35b-a3b/results/README.md) | 35B baselines, step ladder, typev2 vs 27B, PLE FP8 vs BF16 & NVMe vs RAM, MoE noise, turns, restores |
| [`qwen3.8-27b/vllm/v0.33.0/`](qwen3.8-27b/vllm/v0.33.0/README.md) | 16 zero-fuzz vLLM 0.33.0 patches:<br>v1 (E003, E005, E006a/b/c, E031), v2 (E042–E047, E052, E053), E058, E059; E059's direction file |
| [`qwen3.8-27b/lmcache/v0.5.6/`](qwen3.8-27b/lmcache/v0.5.6/README.md) | 5 LMCache 0.5.6 patches (E014, E030, E033, E034, E062) + bitwise kv_probe test patch |
| [`qwen3.8-27b/vllm/v0.28.0/`](qwen3.8-27b/vllm/v0.28.0/README.md) | Earlier vLLM 0.28.0 E003 patch, superseded by 0.33.0 |
| [`qwen3.8-27b/results/`](qwen3.8-27b/results/README.md) | Every 27B experiment (adopted, dead, blocked, open) + [step-anatomy.md](qwen3.8-27b/results/step-anatomy.md) |

## Scope & license

One rig, one folder per model. The patches do not try to be general. Other GPUs, models, quantizations, and engine versions are untested and unsupported—hand the repo to your coding agent and let it adapt the method with [`skills/port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md).

Patches were co-authored with coding agents (Claude, Codex, Grok, Gemini; credited per card), then reviewed, tested, and measured in production by us. Licensed under Apache-2.0 (same as vLLM and LMCache).
