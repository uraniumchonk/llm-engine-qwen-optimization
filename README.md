# llm-engine-qwen-optimization

vLLM and LMCache patches—plus a coding-agent playbook—for serving hybrid Qwen models (Gated DeltaNet + attention) with speculative decoding on **2× RTX 3090 (PCIe peer-to-peer through a switch, no NVLink)**.

> **Live in production (since 2026-12-05; v2.3 since 2026-12-13):** **Qwen4-35B-A3B** (MoE, W4A16 experts + FP8 PLE on NVMe, MTP with 4 probabilistic drafts at 1–2 requests and 2 from 3 up). It replaced **Qwen3.8-27B** (AWQ-INT4 + DFlash2), whose patch set and results remain below.
>
> **v2.3 status:** live since 2026-12-13 00:28: v2.2 plus one patch. A request that computes its prompt (nothing served from cache) now holds about its prompt's KV blocks plus a fixed number while it runs, instead of about twice its prompt's blocks. No speed change expected; not timed.

<details>
<summary><strong>Earlier versions: v2.2, v2.1, v2</strong></summary>

- **v2.2** ran from 2026-12-12 10:20 to 2026-12-13 00:27: v2.1 plus two engine-exit fixes (a QSA prefill workspace that does not fit is halved instead of ending the engine; a resumed request's chunk no longer trips the in-block checkpoint guard, which ended the engine four times that morning).
- **v2.1** ran from 2026-12-12 06:18 to 10:20: v2 plus three patches (the copy-on-write guard completed, an RTX 3090 tile table for QSA attention, a fitted draft-head correction) and LMCache's in-memory tier at 24 GiB instead of 48.
- **v2** ran from 2026-12-11 09:51. Its first run that morning (06:05 to 07:54) was rolled back after broken replies caused by the prefix cache, not by v2's decoding: cached recurrent state is laid out by the draft count (3 in v1, 4 in v2) and the LMCache key does not carry it. The store is now emptied at every switch between builds.

</details>

[Qwen4-35B-A3B](#qwen4-35b-a3b) · [Other builds](#other-builds) · [Coding agent](#use-it-with-your-coding-agent) · [Findings & traps](#key-findings--traps) · [Previous stack (27B)](#previous-stack-qwen38-27b) · [Repo map](#whats-inside)

---

## Qwen4-35B-A3B

49 zero-fuzz vLLM patches on PR #71659 (`23ead69`, before any release supported Qwen4)—25 initial patches, E091 build fix (12-05), E059 uncensored switch (12-06), 16 v2 patches (12-11, E100–E106), 3 v2.1 patches (12-12, E106, E106c), 2 v2.2 patches (12-12, E106f, E106g) and 1 v2.3 patch (12-13, E106h)—plus 4 new LMCache 0.5.6 patches stacked on the 27B set.

Full setup: [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md) · Complete tables: [`qwen4-35b-a3b/results/`](qwen4-35b-a3b/results/README.md)

![Qwen4-35B-A3B on 2x RTX 3090: upstream build without patches vs our patches (v2), aggregate tok/s at 1-8 requests](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/qwen4_35b_toks_upstream_vs_patches_20261211.svg)

*Measured in two sessions (dates in the legend), same six prompts. All five arms: [throughput sweep](#throughput-sweep-upstream--v1--v2-temperature-0). The charts on this page show v2 of 2026-12-11; v2.1 was measured against v2 only on the sampled replay below, and v2.2 and v2.3 (live since 2026-12-13 00:28) were not timed, so they are not redrawn.*

### v2.1 against v2 (2026-12-12, same session)

Sampled replay of 81 of our agent requests (not published), each tree with its production flags; change with its 95% interval, paired by request:

| Workload | v2 | v2.1 | Change |
|---|---:|---:|---:|
| **Sampled replay (1 req)** | 399.4&nbsp;tok/s<br>*(8.110&nbsp;ms)* | **408.2&nbsp;tok/s**<br>*(8.068&nbsp;ms)* | +2.2%<br>*(−0.4 to +4.9)* |
| **Sampled replay (4 req)**<br>*(per stream)* | 217.5&nbsp;tok/s | **225.8&nbsp;tok/s** | +3.8%<br>*(+1.6 to +6.1)* |

- The 1-request interval includes zero; the decode step is 0.5% shorter (−0.8% to −0.2%). Aggregate at 4 requests 676.8 → 689.8 tok/s (+1.9%, one pass each). 0 errors in 81 requests in each of the four passes.
- What changed: [v2.1 cards](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#cards-v21-patches-4446-in-production-since-2026-12-12). v2.2 is v2.1 plus two engine-exit fixes, and v2.3, live, is v2.2 plus one patch for the KV blocks of computed prompts; neither was timed: [v2.2 cards](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#cards-v22-patches-4748-in-production-since-2026-12-12), [v2.3 cards](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#cards-v23-patch-49-in-production-since-2026-12-13).

### v2 against v1 (2026-12-11, same window)

v2 (live 2026-12-11 09:51 to 2026-12-12 06:18, then v2.1) vs v1 (previous build, 2026-12-05 to 12-11), one run each on the same model folder and test LMCache pair, each arm on its own freshly emptied test cache:

| Workload | v1<br>*(previous)* | v2 | Change |
|---|---:|---:|---:|
| **Sampled replay (1 req)**<br>*(41 agent requests, own sampling)* | 339.7&nbsp;tok/s<br>*(8.56&nbsp;ms,<br>1.919 acc/step)* | **387.9&nbsp;tok/s**<br>*(8.24&nbsp;ms,<br>2.211 acc/step)* | **+14.2%** |
| **Long prompts (1 req, sampled)**<br>*(16K–254K prompt × 1K–8K out)* | 300.0–379.4&nbsp;tok/s | **332.0–429.0&nbsp;tok/s** | **11 / 12 faster**<br>*(+1.5%–23.3%)* |
| **typev2 numeric (temp 0)**<br>*(aggregate, 1 / 4 / 8 streams)* | 444 / 1,091 / 1,703 | **572 / 1,172 / 1,870** | **+29% / +7% / +10%** |
| **typev2 code (temp 0)**<br>*(aggregate, 1 / 4 / 8 streams)* | 353 / 800 / 1,309 | **412 / 864 / 1,398** | **+17% / +8% / +7%** |
| **KV pool**<br>*(production engine, 262K max len)* | 584,403 tokens | 561,182 tokens | −4.0% |

- **Other `typev2` categories (aggregate, 1 / 4 / 8 streams):** `prose` +1% to +4%, `mixed` −1% to +5%; `chitchat` −9% to −12% and `realjob` −6% to +5% (cells for these two types moved up to ~30% between repeat runs in other windows, so one run does not separate builds).
- **Per-lever breakdown (all lossless by construction):** [`qwen4-35b-a3b/results/`](qwen4-35b-a3b/results/README.md#v2-against-v1-2026-12-11-one-window).

<details>
<summary><strong>v1 vs v2 charts: output types (typev2) &amp; long prompts (16K–254K)</strong></summary>

![Qwen4-35B-A3B output types (typev2), v1 vs v2: decode tok/s at 1 request](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/qwen4_35b_typev2_v1_to_v2_20261211.svg)

![Qwen4-35B-A3B long prompts, v1 vs v2: decode tok/s at 16K to 254K prompt tokens and 1K to 8K output tokens](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/qwen4_35b_long_prompts_v1_to_v2_20261211.svg)

</details>

### Throughput sweep: upstream → v1 → v2 (temperature 0)

**2026-12-05 window** (six bench prompts, temperature 0, one run per level):

| Requests | No patches<br>*(MTP off)* | Third-party<br>*(MTP 1)* | Our stack<br>*(MTP 2)* | vs no patches | vs third-party |
|---:|---:|---:|---:|---:|---:|
| **1** | 125.1 tok/s | 173.1 tok/s | **282.0 tok/s** | **2.25×** | **1.63×** |
| **2** | 222.3 tok/s | 293.1 tok/s | **457.8 tok/s** | **2.06×** | **1.56×** |
| **4** | 387.1 tok/s | 523.7 tok/s | **741.4 tok/s** | **1.92×** | **1.42×** |
| **8** | 630.7 tok/s | 779.4 tok/s | **1,130.3 tok/s** | **1.79×** | **1.45×** |

**2026-12-11 window** (same six-prompt temperature-0 method, v1 vs v2; undersells v2 because probabilistic drafts lose ~10% on temperature-0 requests, see [E105g card](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#e105g-probabilistic-mtp-drafts-cut-to-the-requests-top-k--top-p-in-two-kernels)):

| Requests | v1<br>*(3 / 2 greedy)* | v2<br>*(4 / 2 sampled)* | v2 / v1 |
|---:|---:|---:|---:|
| **1** | 322.3 tok/s | **340.1 tok/s** | 1.06× |
| **2** | 488.5 tok/s | 481.0 tok/s | 0.98× |
| **4** | 781.1 tok/s | **817.5 tok/s** | 1.05× |
| **8** | 1,171.2 tok/s | 1,171.2 tok/s | 1.00× |

### Latency, long context, and reliability

| Metric | Before | After | Main drivers |
|---|---|---|---|
| **Decode step**<br>*(1 req, temp-0 sweep)* | 9.66&nbsp;ms<br>*(PR tree, MTP 1)* | **7.39&nbsp;ms** *(v2, MTP 4)*<br>7.49&nbsp;ms *(12&#8209;05, MTP 2)* | • PCIe IPC all-reduce &amp; IPC all-gather (E105k, E105n)<br>• Async NVMe PLE overlap (E066, E072, E080)<br>• Small-M GEMM, exact &amp; pruned heads (E067, E071, E105c, E105h)<br>• Fused MoE rounds 1–4 (E070, E074, E081, E100) |
| **Short agent turn TTFT**<br>*(128K cached history)* | +50: 121&nbsp;ms<br>+200: 295&nbsp;ms | **+50: 62–67&nbsp;ms**<br>**+200: 69–73&nbsp;ms** | • Lookup gate, in-block turn, tokenizer memo (E083)<br>• Prefill CUDA graph list |
| **Concurrent LMCache restores**<br>*(6 agents × 140K, 36 restores)* | 2 of 36 failed | **0 of 36 failed** | • Retrieve relock (E085)<br>• kv_load_failure_policy: recompute |
| **KV pool**<br>*(262,144 max context, BF16 KV)* | — | **562,153 tokens** *(v2.2, v2.3)*<br>561,182 *(v2, v2.1)*<br>584,403 *(v1)*<br>597,328 *(12&#8209;05)* | Start-log readings of production configs |

Every number above was recounted from the raw run files.

<details>
<summary><strong>Step-time breakdown (9.7 → 7.4 ms) &amp; 35B vs 27B by prompt type (typev2)</strong></summary>

![Qwen4-35B-A3B decode step time per patch stage: 9.7 to 7.4 ms (v2)](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/raw/main/images/qwen4_35b_step_time_by_stage_20261211.svg)

Per-stream decode tok/s at 1 stream on the [`typev2`](skills/measurement/references/typev2-method.md) suite (2026-12-05 vs 2026-11-28, 2 repeats, temp 0):

| Prompt type | Qwen3.8-27B v2<br>*(DFlash2 K=7)* | Qwen4-35B-A3B<br>*(12-05, MTP 2)* |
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

One process serves both a normal and an uncensored model name: each request can remove published refusal directions from the residual stream at run time (`vllm_xargs {"meow_abl": a}`), with a llama-swap filter injecting the flag on the second name and stripping it from the plain name. Both direction files ship with sources and licenses.

| Model | Refusal rate | Quality KL | Status &amp; card |
|---|---|---|---|
| **Qwen4-35B-A3B**<br>*(a = 1.5, 2026&#8209;12&#8209;05)* | 90% → **1%**<br>*(keyword, 100 en prompts)* | 0.14 chat KL(top-5)<br>*(rerun floor: 0.017)* | Served as trial *(missed quality gate)*<br>[35B E059 card](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#e059-per-request-refusal-direction-removal-uncensored-mode-redone-for-qwen4) |
| **Qwen3.8-27B**<br>*(2026&#8209;11&#8209;29)* | 91% → **12%**<br>*(judge-rated)* | 0.0048 harmless KL | Production on 27B<br>[27B E059 card](qwen3.8-27b/vllm/v0.33.0/README.md#e059-per-request-refusal-direction-removal-uncensored-mode) |

---

## Other builds (quick lookup)

<a id="other-builds"></a>
Builds on similar consumer GPUs, ours and other people's. Each row links to its details below. Numbers come from each build's own page and benchmark, so compare them roughly.

| Build | GPUs | Model | Weights · KV | Drafter | 1 req | Our patches |
|---|---|---|---|---|---:|---|
| [This repo, live](#ob-ours-35b) | 2× 3090<br>*(PCIe, no NVLink)* | Qwen4&#8209;35B&#8209;A3B | W4A16 + FP8 PLE<br>BF16&nbsp;·&nbsp;562K | MTP 4<br>*(probabilistic)* | 340&nbsp;tok/s<br>*(temp&nbsp;0)* | — |
| [This repo, previous](#ob-ours-27b) | 2× 3090<br>*(PCIe, no NVLink)* | Qwen3.8&#8209;27B | AWQ-INT4<br>FP8&nbsp;·&nbsp;467K | DFlash2 W4A16<br>*(K=7)* | 130–507<br>tok/s | — |
| [TheInfamousJrod<br>27B, 4 GPUs](#ob-jrod-27b) | 4× 3090<br>*(2 NVLink pairs)* | Qwen3.8&#8209;27B | BF16<br>BF16&nbsp;·&nbsp;262K | DFlash2 Kapitsa<br>*(W4A16, k=11)* | 327&nbsp;tok/s | yes<br>*(8 patches)* |
| [TheInfamousJrod<br>27B, 2 GPUs](#ob-jrod-27b) | 2× 3090<br>*(1 NVLink pair)* | Qwen3.8&#8209;27B | official FP8<br>BF16&nbsp;·&nbsp;131K | DFlash2 Kapitsa<br>*(W4A16, k=11)* | 330&nbsp;tok/s | yes<br>*(8 patches)* |
| [TheInfamousJrod<br>35B, 2 GPUs](#ob-jrod-35b) | 2× 3090<br>*(1 NVLink pair)* | Qwen4&#8209;35B&#8209;A3B | NVFP4 + INT8 dense<br>BF16&nbsp;·&nbsp;602K | DFlash2<br>*(k=7)* | 340&nbsp;tok/s | no |
| [TheInfamousJrod<br>35B, 4 GPUs](#ob-jrod-35b) | 4× 3090, EP 4<br>*(2 NVLink pairs)* | Qwen4&#8209;35B&#8209;A3B | NVFP4 + INT8 dense<br>BF16&nbsp;·&nbsp;1.13M | DFlash2<br>*(k=7)* | 334&nbsp;tok/s | no |
| [TheInfamousJrod<br>35B, RTX 5090](#ob-jrod-35b) | 1× RTX 5090 | Qwen4&#8209;35B&#8209;A3B | NVFP4<br>NVFP4 QSA&nbsp;·&nbsp;1.12M | DFlash2<br>*(k=7)* | 480&nbsp;tok/s | no |

<details>
<summary>Details and sources</summary>

<a id="ob-ours-35b"></a>
**This repo, live (Qwen4-35B-A3B, v2.3).** Aggregate tok/s at 1 request from the temperature-0 sweep of 2026-12-11 [above](#qwen4-35b-a3b) (v2 column, one run; v2.1, v2.2 and v2.3 were not run on it, see [v2.1 against v2](#v21-against-v2-2026-12-12-same-session)), KV pool from the v2.3 production engine's start log (562,153 tokens, as on v2.2; 561,182 on v2 and v2.1). v1, the previous build, read 584K and 322 tok/s; the 2026-12-05 stack read 597K and 282 tok/s with MTP 2 (one run per level). Patch set: [`qwen4-35b-a3b/`](qwen4-35b-a3b/).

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

- **No NVLink does not mean no P2P.** Our GeForce RTX 3090s run peer-to-peer at ~26 GB/s per direction (1.35 µs) through a PCIe switch using NVIDIA's open kernel modules + the GeForce P2P patch. On 35B (MTP 1, 2026-12-04), FlashInfer PCIe IPC all-reduce beat P2P-off by 10–15% at 1 req and 12.5–30.7% at 4/6/12/16/24 req (54.6% at 8, where P2P-off dipped below its 6-req level). Setup & traps: [`hardware/pcie-p2p.md`](hardware/pcie-p2p.md).
- **The 20 GB PLE table does not need to sit in RAM.** Reading rows from NVMe while layer 0 computes (`E066`, `E072`) matches upstream pinned RAM even with the page cache dropped (our rig: 12-core Ryzen 9 5900X, WD SN850X). A reader on an 8-core CPU reported pinned RAM 13–22% faster; fewer cores and other SSDs are untested here ([details](qwen4-35b-a3b/README.md#before-you-change-these-for-your-machine)).
- **MoE runs do not repeat bit for bit.** Sending the same request alone three times to one server matched in 0 of 560 prompt positions. Our `E069` test switch makes repeats identical at an 18–23% speed cost. Quality checks therefore compare against a rerun floor measured the same way; the FP8 PLE table vs the official BF16 table falls inside that floor, so production uses FP8.
- **Silent KV corruption on hybrid CoW copy (`E031`).** vLLM 0.33.0 de-duplicated per-layer KV views by `(device, data_ptr())` alone, skipping attention and drafter views that shared a start address with a GDN state (KL 1.2e-2 before the fix; bitwise exact after).
- **`torch.compile` hiding a passing kernel (`E006a → E006c`).** Tracing froze `x.shape[0] <= 16`, so the compiled graph never called the Triton GEMM. Only `nsys` kernel names revealed it.
- **Profiler distortion (`E020`, `E026`).** `nsys --cuda-graph-trace=node` inflated a CUDA graph launch from 58 µs to 954 µs.

### Reusable method & measurement tools

- **Playbooks:** [`optimization-method`](skills/optimization-method/SKILL.md) (top-down profiling, hypothesis cards, switch-gated patches) and [`port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md) (including [`derive-constants.md`](skills/port-to-your-hardware/references/derive-constants.md)).
- **Scripts ([`skills/measurement`](skills/measurement/SKILL.md)):** [`step_probe.py`](skills/measurement/scripts/step_probe.py) (step time and acceptance from `/metrics`), [`logit_diff.py`](skills/measurement/scripts/logit_diff.py) (top-20 logit KL against a same-build noise floor), [`typev2_bench.py`](skills/measurement/scripts/typev2_bench.py) (6-type throughput suite), plus [`traps.md`](skills/measurement/references/traps.md) and dead ends kept with their numbers.

---

## Previous stack: Qwen3.8-27B

Production stack until 2026-12-05 (15 vLLM 0.33.0 patches across sets v1/v2 + 5 LMCache 0.5.6 patches, compared against the unpatched vLLM 0.33.0 wheel on 2026-11-28, Ryzen 9 5900X, 300 W GPU limit). The folder also holds patch 16, the E059 uncensored switch (in production from 2026-11-29).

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
| **Agent-loop TTFT**<br>*(29.5K turns, fixed system & tools)* | p50 796&nbsp;ms<br>p90 1,247&nbsp;ms | **p50 230&nbsp;ms**<br>**p90 538&nbsp;ms** | **E031**: 64-token prefix hits inside 1,600-token hybrid blocks + CoW copy fix |
| **Decode step**<br>*(1 req, greedy, short prompt, 6 runs)* | 25.11–26.03&nbsp;ms | **15.81–15.84&nbsp;ms** | • v1: E003, E005, E006a/b/c, E031, PCIe IPC *(18.25–18.31 ms)*<br>• v2: E042–E047, Triton GDN decode, E052, E053 |
| **Decode step by context**<br>*(16K / 64K / 128K)* | 16K:&nbsp;26.0&nbsp;ms<br>64K:&nbsp;27.9&nbsp;ms<br>128K:&nbsp;29.1&nbsp;ms | **16K:&nbsp;16.6&nbsp;ms**<br>**64K:&nbsp;18.1&nbsp;ms**<br>**128K:&nbsp;20.1&nbsp;ms** | Same series |
| **Decode tok/s per stream**<br>*(typev2, 6 types)* | 0.33.0, no patches | **+57–65%** *(1 stream)*<br>**+29–44%** *(4 streams)* | e.g., 1 stream:<br>numeric 312 → 507, code 269 → 434 tok/s |
| **First token after prefix hit**<br>*(+50 tok on 16K / 64K / 128K)* | 16K:&nbsp;166&nbsp;ms<br>64K:&nbsp;940&nbsp;ms<br>128K:&nbsp;562&nbsp;ms | **16K:&nbsp;83&nbsp;ms**<br>**64K:&nbsp;106&nbsp;ms**<br>**128K:&nbsp;197&nbsp;ms** | • **E031**: 64-token hits<br>• **E047**: short-prefill kernel |
| **GPU KV pool** | 393,229&nbsp;tokens | **466,666&nbsp;tokens**<br>*(+18.7%)* | **E005**: VLLM_KV_GROUP_SIZE=16 removes padding for 5 drafter layers |
| **LMCache L2 disk use**<br>*(test workload)* | 11.30 GB | **6.39 GB**<br>*(−43%)* | **E014**: GDN & drafter states stored at checkpoints (K=4) |
| **LMCache lookup latency**<br>*(4 parallel agent chains)* | 396.2&nbsp;ms | **30.7&nbsp;ms** | **E033**: skip locally held chunks, 5 ms lookup wait budget |
| **LMCache L1 under pressure**<br>*(1 GB L1, 4 chains)* | hits dropped to 0 twice | **no drops** | **E034**: synchronous eviction on allocation failure, reserve fallback |
| **Failed / aborted LMCache load**<br>*(fault injection, 2026-12-02)* | died at 1st failed<br>or 2nd aborted | **0 deaths**<br>*(6 failed, 80 aborted)* | **E062**: backport of upstream LMCache #5938 |

v2 output is not bitwise identical to v1: top-20 decode logit KL is 4.4–4.7e-4, with 99.45–99.56% top-1 agreement.

</details>

---

## What's inside

| Path | Contents |
|---|---|
| [AGENTS.md](AGENTS.md) | Entry point for coding agents: guardrails, routes, writing rules |
| [scripts/](scripts/) | apply.sh (zero-fuzz patcher on scratch copy first)<br>and check-upstream.sh |
| [skills/](skills/) | Agent skills: apply-patch-set, port-to-your-hardware,<br>optimization-method, measurement, engine-internals |
| [hardware/pcie-p2p.md](hardware/pcie-p2p.md) | PCIe P2P on GeForce RTX 3090 without NVLink:<br>PCIe switch, open kernel modules with P2P patch,<br>measured gains, traps |
| [qwen4-35b-a3b/vllm/pr71659-23ead69/](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md) | 49 zero-fuzz patches on vLLM PR #71659 head 23ead69<br>(v1, E091, E059, v2 E100–E106, v2.1 E106/E106c,<br>v2.2 E106f/E106g, v2.3 E106h), per-patch cards, E059 direction file,<br>and ext/meow_gdn_split source |
| [qwen4-35b-a3b/lmcache/v0.5.6/](qwen4-35b-a3b/lmcache/v0.5.6/README.md) | 27B LMCache set (by relative path) + E041, E078, E084, E085 |
| [qwen4-35b-a3b/results/](qwen4-35b-a3b/results/README.md) | 35B v2 vs v1 (replay, typev2, long prompts, CPU load),<br>baselines, step ladder, PLE FP8/BF16 &amp; NVMe/RAM, turns |
| [qwen3.8-27b/vllm/v0.33.0/](qwen3.8-27b/vllm/v0.33.0/README.md) | 16 zero-fuzz vLLM 0.33.0 patches:<br>v1 (E003–E031), v2 (E042–E053), E058, E059 + direction file |
| [qwen3.8-27b/lmcache/v0.5.6/](qwen3.8-27b/lmcache/v0.5.6/README.md) | 5 LMCache 0.5.6 patches (E014, E030, E033, E034, E062)<br>+ bitwise kv_probe test patch |
| [qwen3.8-27b/vllm/v0.28.0/](qwen3.8-27b/vllm/v0.28.0/README.md) | Earlier vLLM 0.28.0 E003 patch, superseded by 0.33.0 |
| [qwen3.8-27b/results/](qwen3.8-27b/results/README.md) | Every 27B experiment (adopted, dead, blocked, open)<br>+ [step-anatomy.md](qwen3.8-27b/results/step-anatomy.md) |

## Scope & license

One rig, one folder per model. The patches do not try to be general. Other GPUs, models, quantizations, and engine versions are untested and unsupported—hand the repo to your coding agent and let it adapt the method with [`skills/port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md).

Patches were co-authored with coding agents (Claude, Codex, Grok, Gemini; credited per card), then reviewed, tested, and measured in production by us. Licensed under Apache-2.0 (same as vLLM and LMCache).
