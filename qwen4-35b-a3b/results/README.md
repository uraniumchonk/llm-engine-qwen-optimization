# Qwen4-35B-A3B results

Every number below was recounted from the raw result files of the run it names (sweep and bench JSON, Prometheus counters, engine and LMCache logs)—2026-12-05 for the initial tables, and 2026-12-11 for the v2 section (whole-stack tables from one 2026-12-11 window; lever rows from the 2026-12-10/11 windows named in the cards), and 2026-12-12 for the v2.1 section (replay records of one session).

Rig and flags: [`qwen4-35b-a3b/README.md`](../README.md#test-rig) · Patch cards: [vLLM](../vllm/pr71659-23ead69/README.md) · [LMCache](../lmcache/v0.5.6/README.md)

[v2 vs v1](#v2-against-v1-2026-12-11-one-window) · [Baselines](#speed-against-the-baselines-2026-12-05-one-window-one-run-per-level) · [Step ladder](#step-time-at-one-request-by-stage) · [typev2](#per-prompt-type-typev2-against-the-qwen38-27b-2026-12-05) · [PLE FP8/BF16](#ple-table-fp8-vs-the-official-bf16-table-warm-and-cold-page-cache-2026-12-05) · [MoE noise](#run-to-run-noise-on-this-moe-model) · [NVMe/RAM](#ple-table-on-nvme-vs-in-ram-2026-12-05-two-runs-per-arm) · [Turns](#agent-turns-a-short-turn-on-a-long-cached-history-2026-12-05) · [Experiments](#experiments)

Conventions on this page:

- **Aggregate tok/s at 1/2/4/8:** sweep over the six bench prompts of the third-party repo named below (512 generated tokens each, temperature 0, thinking off). Level `n` runs `ceil(6/n)` rounds covering all six prompts. One run per level unless stated.
- **Step at 1 request:** `1000 × (1 + accepted draft tokens per step) / per-stream decode tok/s`, from the 1-request level of the sweep (decode only; time to first token excluded).
- **Repeat spread:** same-config repeats in one window differ by up to about ±5% per level; smaller differences are not treated as separated.
- **Rig & unpublished code:** all runs are on one machine, one pair of RTX 3090 on PCIe (no NVLink), vLLM PR #71659 tree. Measured trees also held E059 (published 2026-12-06 as patch 27) and unpublished E079 research code (direction files with multiple candidate sets, activation capture, norm-preserving and rank-k rows); neither was switched on in any run here.

---

## v2.1 against v2 (2026-12-12, one session)

v2.1 (production 2026-12-12 06:18 to 10:20, then v2.2: v2.1 plus two engine-exit fixes, patches 47–48; since 2026-12-13 00:28 v2.3: v2.2 plus patch 49, E106h; neither timed) is v2 plus patches 44–46 ([cards](../vllm/pr71659-23ead69/README.md#cards-v21-patches-4446-in-production-since-2026-12-12)):

- **Patches:** the E106 guard completed, E106c (sm_86 QSA tile table), the E106 head fix (a fitted correction folded into the draft lm_head; our fitted file is not published).
- **Session:** both trees in one test session before the swap, with their production flags, KV pool 561,182 tokens; sampled replay of 81 of our agent requests (not published), at 1 request and then 4 at a time.
- **Change:** paired by request, 95% bootstrap interval over requests.

| Measure | v2 | v2.1 | Change |
|---|---:|---:|---:|
| **Decode tok/s, 1 req** | 399.4 | **408.2** | +2.2%<br>*(−0.4 to +4.9)* |
| **Decode step, 1 req** | 8.110&nbsp;ms | **8.068&nbsp;ms** | −0.5%<br>*(−0.8 to −0.2)* |
| **Per-stream decode tok/s, 4 req** | 217.5 | **225.8** | +3.8%<br>*(+1.6 to +6.1)* |
| **Aggregate tok/s, 4 req** | 676.8 | **689.8** | +1.9%<br>*(one pass each)* |

- The 1-request tok/s interval includes zero. 0 errors in 81 requests in each of the four passes.
- One session, one pass per arm and level; the three patches were not timed one by one in the engine (cards).

## v2 against v1 (2026-12-11, one window)

- **v1** (production 2026-12-05 to 12-11, the previous build): 27 patches; MTP 3 greedy drafts at 1–2 requests and 2 from 3 up, local argmax.
- **v2** (production 2026-12-11 09:51 to 2026-12-12 06:18, then [v2.1](#v21-against-v2-2026-12-12-one-session)): 43 patches (switches in [model README](../README.md#production-environment-switches)); MTP 4 probabilistic drafts at 1–2 requests and 2 from 3 up, block verification.
- **First v2 run:** 2026-12-11 06:05–07:54, rolled back to v1 after broken replies. The cause was the prefix cache, not v2's decoding or sampling:
  - The cached recurrent state (GDN and PLE state pages) is laid out by the draft count (3 in v1, 4 in v2). LMCache's object key does not carry that layout, and both builds read one store, so each build restored state the other had written.
  - In a test window a build restoring the other build's cached state gave broken first replies; on its own cache, none in 40.
  - The store is now emptied at every switch between builds; v2 went live again on an empty store.
- **Window:** 2026-12-11 06:15–06:45, both on the production model folder (Qwen's 2026-12-07 MTP weights), v1 first then v2, each a fresh engine with the same test LMCache server pair (emptied before each arm) and no unpublished code switched on. **One run per version.** Usual background load: 1-minute load about 8–18.

### Sampled replay of our own traffic

41 recorded agent requests at their own sampling settings (not published), 1 request at a time, no added load. This and `typev2` are the v2-vs-v1 comparison (`decode tok/s = (output tokens − 1 per request) / decode time`; `step = decode time / steps`):

| Arm | Decode tok/s | Step | Accepted / step | 1-min load at start |
|---|---:|---:|---:|---:|
| v1 | 339.7 | 8.56&nbsp;ms | 1.919 | 8.4 |
| **v2** | **387.9** *(+14.2%)* | **8.24&nbsp;ms** | **2.211** | 18.6 |

### Temperature-0 sweep (six bench prompts)

Conventions above (the 2026-12-05 method). Aggregate tok/s at 1/2/4/8 requests:

| Arm | 1 req | 2 req | 4 req | 8 req | Per-stream<br>*(1 req)* | Accepted / step<br>*(1 req)* | Step<br>*(1 req)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 322.3 | 488.5 | 781.1 | 1,171.2 | 335.85 | 1.714 | 8.08&nbsp;ms |
| **v2** | **340.1** | 481.0 | **817.5** | 1,171.2 | **362.68** | 1.679 | **7.39&nbsp;ms** |

- **Caveat:** this sweep undersells v2—at temperature 0 its probabilistic drafts give back their acceptance gain (E105g card: temperature-0 requests lose ~10% vs greedy drafts on the same build; accepted/step at 2/4/8 req: `1.586 / 1.333 / 1.324` for v1, `1.628 / 1.269 / 1.202` for v2).
- **KV pool** on the production engine (start log, 262,144 max context): v1 `584,403` tokens, v2 `561,182` tokens.

### typev2 (v1 vs v2)

256 max tokens, temperature 0, mean of 2 repeats in one run. Aggregate tok/s at 1 / 4 / 8 streams:

| Type | 1 stream<br>*(v1 → v2)* | 4 streams<br>*(v1 → v2)* | 8 streams<br>*(v1 → v2)* |
|---|---:|---:|---:|
| **numeric** | 443.8 → **572.4**<br>*(+29.0%)* | 1,090.5 → **1,171.8**<br>*(+7.4%)* | 1,702.7 → **1,869.5**<br>*(+9.8%)* |
| **code** | 353.2 → **411.5**<br>*(+16.5%)* | 800.2 → **863.9**<br>*(+8.0%)* | 1,309.1 → **1,398.3**<br>*(+6.8%)* |
| **prose** | 240.2 → 245.5<br>*(+2.2%)* | 675.3 → 683.6<br>*(+1.2%)* | 1,055.2 → 1,093.2<br>*(+3.6%)* |
| **mixed** | 291.5 → 306.2<br>*(+5.0%)* | 777.8 → 798.7<br>*(+2.7%)* | 1,234.8 → 1,225.7<br>*(−0.7%)* |
| **realjob** † | 234.1 → 239.9<br>*(+2.5%)* | 481.1 → 504.2<br>*(+4.8%)* | 748.9 → 706.6<br>*(−5.6%)* |
| **chitchat** † | 130.2 → 118.8<br>*(−8.8%)* | 389.5 → 343.0<br>*(−11.9%)* | 633.0 → 568.3<br>*(−10.2%)* |

**† Repeat spread:** in other windows the same build's `chitchat` and `realjob` cells moved by up to ~30% between repeat runs (`code` and `numeric` by under 3%), so one run does not separate the two versions on `chitchat` and `realjob`.

### Long prompts (v1 vs v2)

1 request, server-default sampling, output length forced; decode tok/s:

| Prompt<br>*(tokens)* | 1K output<br>*(v1 → v2)* | 4K output<br>*(v1 → v2)* | 8K output<br>*(v1 → v2)* |
|---:|---:|---:|---:|
| **16,374** | 300.0 → **332.0**<br>*(+10.7%)* | 319.7 → **387.1**<br>*(+21.1%)* | 333.0 → **371.8**<br>*(+11.6%)* |
| **65,526** | 317.3 → **384.5**<br>*(+21.2%)* | 355.2 → 347.2<br>*(−2.3%)* | 360.4 → **425.3**<br>*(+18.0%)* |
| **131,062** | 331.3 → **377.3**<br>*(+13.9%)* | 353.7 → 361.6<br>*(+2.2%)* | 379.4 → **419.0**<br>*(+10.5%)* |
| **253,885** | 349.7 → 355.1<br>*(+1.5%)* | 352.3 → **395.7**<br>*(+12.3%)* | 348.0 → **429.0**<br>*(+23.3%)* |

- **Repeat spread:** single decode cells moved by up to ~20% between repeat runs in other windows—read the rows, not one cell.
- **Time to first token** (3 requests per prompt size; one run, no prefill claim—repeat runs elsewhere were within 2%):
  - `16K`: v1 `1.53–1.60 s`, v2 `1.59–1.76 s` · `64K`: `6.40–6.52` / `6.59–6.96 s` · `128K`: `13.19–13.34` / `13.56–13.88 s` · `254K`: `27.18–27.46` / `28.13–28.92 s` (v1 `9,245–10,680` prompt tok/s, v2 `8,778–10,329`).

### Under CPU load (v1 vs v2)

Same 41-request sampled replay with busy-loop processes on the 24 hardware threads next to the engine:

| Added load | v1 tok/s<br>*(step, acc/step)* | v2 tok/s<br>*(step, acc/step)* | v2 vs v1 |
|---|---:|---:|---:|
| **none** | 339.7<br>*(8.56&nbsp;ms, 1.919)* | **387.9**<br>*(8.24&nbsp;ms, 2.211)* | **+14.2%** |
| **24 at nice 19** | 326.8<br>*(8.80&nbsp;ms, 1.889)* | **394.3**<br>*(8.47&nbsp;ms, 2.355)* | **+20.6%** |
| **12 at nice 0** | 320.3<br>*(8.75&nbsp;ms, 1.812)* | **387.2**<br>*(8.47&nbsp;ms, 2.289)* | **+20.9%** |
| **24 at nice 0** | 281.4<br>*(10.31&nbsp;ms, 1.913)* | **319.5**<br>*(10.32&nbsp;ms, 2.311)* | **+13.5%** |

24 processes at `nice 19` or 12 at normal priority cost each version 2–3% in step time; 24 at normal priority cost 20% (v1) and 25% (v2), equalizing step time so v2's lead comes from accepted tokens per step alone.

### v2 levers, measured one at a time (2026-12-10 and 12-11)

Each row is an A/B in one window on the stack built up to that lever, 1 request, our sampled replay of 81 agent requests (not published); details and spreads in each card:

| Lever | Patch | Effect at 1 request |
|---|---|---|
| **64K pruned draft head** | E105c | step −0.35&nbsp;ms, ~+4% tok/s |
| **GDN verify kernel split over CTAs** | E105f | step 8.20 → 8.07&nbsp;ms, +1.4% |
| **Probabilistic drafts cut to top-k / top-p (two kernels)** | E105g | 344.5 → 360.1 tok/s (+4.5%), accepted/step +9.6% *(first version)* |
| **4 drafts at 1 request** *(speculative config)* | — | 360.1 → 371.2 tok/s *(one run)*, 368.9 in a second window |
| **Exact-candidate target head** | E105h | step 8.65 → 8.41&nbsp;ms, 375.3 → 388.5 tok/s (+3.5%) |
| **MTP input projections replicated** | E105i | step −0.2&nbsp;ms, 381.6 → 390.9 tok/s |
| **Draft top-K 32 per rank** | E105g | step −0.14&nbsp;ms, paired acceptance ratio 1.000 |
| **IPC all-gather** | E105k | step 8.21 → 8.19&nbsp;ms *(inside spread)*, NCCL kernels/step 7 → 0 |
| **All-reduce fused into combine + norm** | E105n | step −0.14 / −0.12&nbsp;ms *(two pairs)*, bit-identical |
| **Fused MoE round 4, bit 32** | E100 | not timed alone in engine *(microbench ~−2 to −3% of MoE block at M ≤ 4)* |
| **CoW guard** | E106 | step 8.13–8.19&nbsp;ms with, 8.18&nbsp;ms without |

---

## Speed against the baselines (2026-12-05, one window, one run per level)

| Arm | 1 req | 2 req | 4 req | 8 req | Per-stream<br>*(1 req)* | Accepted<br>/ step | Step<br>*(1 req)* | KV pool<br>*(tokens)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **True baseline**<br>*(PR tree, no patches, MTP off, P2P off, upstream PLE)* | 125.13 | 222.25 | 387.09 | 630.67 | 126.21 | — | 7.92&nbsp;ms | 545,961 |
| **Third-party README settings**<br>*(same build, MTP 1)* | 173.14 | 293.13 | 523.65 | 779.44 | 176.82 | 0.782 | 10.08&nbsp;ms | 397,280 |
| **Our vLLM set**<br>*(MTP 2, no LMCache)* | 267.48 | 450.94 | 722.92 | 1,124.23 | 284.86 | 1.134 | 7.49&nbsp;ms | 552,303 |
| **Our full set**<br>*(vLLM + LMCache, 12-05 prod)* | **281.95** | **457.75** | **741.43** | **1,130.30** | **290.16** | **1.174** | **7.49&nbsp;ms** | **597,328** |

- Aggregate tok/s at 1/2/4/8 requests; `--max-model-len 262144` in all four arms. Full set over true baseline: **2.25× / 2.06× / 1.92× / 1.79×**; over third-party settings: **1.63× / 1.56× / 1.42× / 1.45×**. The baseline's step is shorter because it drafts nothing (1 token/step); per request it is the slowest. "Third-party README settings" are from `github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090` for a no-NVLink pair, run on our machine.
- **KV pool & FP8 A/B:** 597,328 tokens with 262,144 max len, `--gpu-memory-utilization 0.92`, BF16 KV, MTP 2, LMCache attached, and `--max-num-batched-tokens 4352` (without LMCache and that flag: 552,303). In an earlier pre-merge A/B (2026-12-05, 2 runs each, means), FP8 KV grew the pool from 343,188 to 563,055 tokens but ran `248.3 / 409.6 / 681.1 / 977.1` vs `263.1 / 442.6 / 739.3 / 1,071.0` tok/s (−5.6 / −7.5 / −7.9 / −8.8%), so we run BF16 KV.

## Step time at one request, by stage

Each row is one arm of one window (2026-12-04 and 12-05); rows from different windows are not an A/B. MTP 1 rows draft 1 token, MTP 2 rows 2:

| Stage | Step at 1 request | Runs |
|---|---:|---:|
| PR tree, MTP 1, all switches off, PLE table on the slower NVMe | 9.66&nbsp;ms | 1 |
| + E058, E046, E047 (256), E045, upstream NVFP4 MTP lm_head | 8.33&nbsp;ms | 1 |
| MTP 2, + E066 async PLE read, PLE table on the faster NVMe | 9.02&nbsp;ms | 1 |
| + E067 dense GEMM | 8.34&nbsp;ms | 1 |
| + E070 fused MoE (cap 16), E071 epilogues, E072 overlap *(same-window base: 8.48 / 8.43)* | 7.66 / 7.68&nbsp;ms | 2 |
| E074 fused MoE v2 (cap 32) + E080 | 7.61 / 7.59&nbsp;ms | 2 |
| + E081 fused MoE v3 | 7.47 / 7.48&nbsp;ms | 2 |
| **Merged set, no LMCache / with LMCache** | **7.49 / 7.49&nbsp;ms** | 1 + 1 |

The first two rows measured only the first bench prompt (`code`) at 1 request; later rows cover all six. **Correction (2026-12-05):** our notes had 7.9 ms and 7.66 ms for rows 5 and 7; those divided by aggregate tok/s, which includes TTFT. On the aggregate basis rows 5, 7, and 8 read 7.89, 7.66, and 7.98 / 7.71 ms.

## Per prompt type (typev2), against the Qwen3.8-27B (2026-12-05)

The `typev2` suite ([method](../../skills/measurement/references/typev2-method.md)), 256 max tokens, 2 repeats, temperature 0. `n1` = decode tok/s of 1 stream; `n4` = aggregate tok/s of 4 streams; `*` = stream gave no content timing, so aggregate tok/s (TTFT included) stands in for `n1`:

| Type | 27B patch set v2<br>*(DFlash2 K=7, 11-28)*<br>*(n1 / n4)* | 35B true baseline<br>*(MTP off)*<br>*(n1\* / n4)* | 35B DFlash2 K=7<br>*(E066 + E067 only)*<br>*(n1\* / n4)* | 35B full set<br>*(12-05, MTP 2)*<br>*(n1 / n4)* |
|---|---:|---:|---:|---:|
| **numeric** | 507.4 / 1,088.1 | 124.7\* / 396.9 | 602.1\* / 1,634.8 | 329.1 / 929.1 |
| **code** | 434.4 / 670.4 | 124.1\* / 393.9 | 281.1\* / 780.2 | 334.5 / 774.7 |
| **realjob** | 281.6 / 252.4 | 103.8\* / 264.0 | 203.7\* / 453.8 | **291.7 / 501.7** |
| **mixed** | 164.7 / 419.9 | 123.5\* / 393.8 | 258.1\* / 661.7 | **299.6 / 787.6** |
| **prose** | 129.6 / 285.8 | 124.2\* / 399.3 | 267.2\* / 626.4 | **260.2 / 693.1** |
| **chitchat** | 106.2 / 202.8 | 114.2\* / 344.2 | 224.5\* / 524.0 | **238.1 / 473.3** |

- The 35B full set beats the 27B on `prose`, `mixed`, `chitchat`, and `realjob` at both levels, and trails on `numeric` and `code` at 1 stream (`code` stopped at 86–87 tokens via EOS).
- The DFlash2 column carries neither E070–E081 nor LMCache, and uses the public drafter (not calibrated on our traffic); not a like-for-like comparison with the full set.
- **Correction (2026-12-05):** the DFlash2 `chitchat` n1 cell first read 146.9 (average of one stream's decode and the other repeat's aggregate stand-in); `224.5*` is the aggregate for both repeats.
- `realjob` and `chitchat` use our own records (not reproducible outside our machine).

## PLE table: FP8 vs the official BF16 table, warm and cold page cache (2026-12-05)

Same full set; only the PLE table file differs (FP8 20.48 GB, BF16 ~41 GB, both on the faster NVMe). Warm order: FP8, BF16, BF16, FP8; cold arms evicted both tables from the page cache right before running. Aggregate tok/s at 1/2/4/8:

| Arm | 1 req | 2 req | 4 req | 8 req | Per-stream<br>*(1 req)* | Accepted<br>/ step |
|---|---:|---:|---:|---:|---:|---:|
| FP8, run 1 | 287.6 | 476.9 | 742.8 | 1,114.4 | 295.7 | 1.201 |
| BF16, run 1 | 283.2 | 462.8 | 732.8 | 1,094.0 | 290.9 | 1.194 |
| BF16, run 2 | 283.1 | 452.9 | 727.6 | 1,138.8 | 291.4 | 1.189 |
| FP8, run 2 | 284.8 | 485.3 | 738.6 | 1,148.7 | 292.3 | 1.180 |
| FP8, cold | 287.1 | 463.4 | 744.8 | 1,091.1 | 296.0 | 1.234 |
| BF16, cold | 285.2 | 467.3 | 727.0 | 1,128.4 | 293.2 | 1.216 |

Quality: teacher-forced top-5 logprobs on frozen token IDs (885 tokens of bench passages, 7,300 tokens of 48 chat replies), each table on two separate server starts with E069's `DET_ALIGN` on. KL(top-5) against the first FP8 start:

| Arm | Bench KL | Bench top-1 | Chat KL | Chat top-1 | Bench NLL | Chat NLL |
|---|---:|---:|---:|---:|---:|---:|
| FP8, second start *(rerun floor)* | 0.00662 | 0.9661 | 0.02596 | 0.9562 | 0.9756 | 0.1949 |
| BF16, first start | 0.00783 | 0.9650 | 0.02717 | 0.9527 | 0.9764 | 0.2015 |
| BF16, second start | 0.00851 | 0.9638 | 0.02660 | 0.9552 | 0.9867 | 0.1992 |

FP8 first start: bench NLL `0.9803`, chat NLL `0.1965`. BF16 second start vs BF16 first start: bench KL `0.00801`, chat KL `0.01414`. Reading: speed and quality differences between the two tables fall inside the same-table rerun spread, and cold-cache arms run at warm speed (short prompts, 1–8 req). We run the FP8 table.

## Run-to-run noise on this MoE model

- **Within one server (2026-12-04):** same request sent alone three times, greedy, 14 items, 560 prompt positions → 0 of 560 positions bit-equal between repeats, KL(top-5) mean `6.13e-2` and `5.59e-2`, identical generations `0/14` and `1/14`. With E069's `VLLM_MEOW_MOE_DET_ALIGN=1`: `560/560`, KL `0`, `14/14`. Cause: upstream Marlin MoE alignment places routes with an atomic counter (E069 card).
- **Between two server starts with `DET_ALIGN` on (table above):** chat KL(top-5) `0.026` (FP8) and `0.014` (BF16).
- **Scale vs 27B:** the Qwen3.8-27B noise levels on [`AGENTS.md`](../../AGENTS.md#how-patches-are-checked) are `1.72e-4` and `4.48e-4` (KL over top-20 decode logits). Different tool and metric, so only orders of magnitude compare: on this MoE model every quality check needs its own same-tool rerun floor and repeats.

## PLE table on NVMe vs in RAM (2026-12-05, two runs per arm)

Full vLLM set, LMCache off; only the PLE read path differs. Aggregate tok/s at 1/2/4/8:

| PLE read | Run 1<br>*(1 / 2 / 4 / 8 req)* | Run 2<br>*(1 / 2 / 4 / 8 req)* |
|---|---:|---:|
| **NVMe, E066 + E072 overlap** | 268.9 / 463.4 / 734.8 / 1,067.9 | 276.1 / 433.8 / 731.6 / 1,072.5 |
| **NVMe, page cache dropped before start** | 275.8 / 453.4 / 723.9 / 1,041.1 | — |
| **Pinned host RAM**<br>*(upstream cpu_offload; ~10.2 GiB/rank from code)* | 273.8 / 452.6 / 755.1 / 1,065.7 | 274.2 / 463.7 / 747.8 / 1,054.7 |

Inside the run spread. Reading rows from NVMe hidden behind layer 0 (E072) matches RAM speed and leaves that RAM free (estimate, not measured: 2 × 10.2 GiB).

## Agent turns: a short turn on a long cached history (2026-12-05)

Server time to first token (ms), median of 3, for +50 and +200 new tokens on a cached parent of 16K / 64K / 128K tokens, LMCache attached:

| Config | 16K<br>+50 | 16K<br>+200 | 64K<br>+50 | 64K<br>+200 | 128K<br>+50 | 128K<br>+200 |
|---|---:|---:|---:|---:|---:|---:|
| vLLM set before E083/E084, no prefill graph list | 124 | 126 | 160 | 166 | 121 | 295 |
| + E083 lmcgate | 116 | 121 | 142 | 143 | 179 | 188 |
| + prefill graph list, tokmemo, lmcgate | 46 | 53 | 57 | 75 | 71 | 121 |
| + inblock | 42 | 53 | 51 | 55 | 65 | 117 |
| + max-num-batched-tokens 4352 | 45 | 53 | 52 | 54 | 66 | 123 |
| **Merged full set, 4 replicate runs** *(min–max of medians)* | **43–45** | **54–61** | **50–54** | **54–59** | **62–67** | **69–73** |

"Prefill graph list" is upstream's `--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,128,256,512]}'`. The first five rows ran in one window on the pre-merge tree; the last row ran on the merged tree, where `128K +200` is lower (`69–73` vs `117–123 ms`; cause not examined).

## Long conversations with LMCache: failed restores (E085) and resident agents (E084)

- **Concurrent restores:** 6 agents × 140,000-token prefixes × 6 rounds (36 restores, one run/arm): without E085, 2 of 36 requests failed (LMCache *"Some keys not found during retrieve!"* 4, vLLM retrieve errors 4, internal errors 2). With E085 and `kv_load_failure_policy: recompute`: **0 of 36**. Merged full set: **0 of 36**.
- **Resident fill test:** unique-prefix agents added one by one, retention `4352`; max agents held fully on GPU at 140K / 180K tokens each: control `3 / 2`, with E084 B3 `4 / 3` (2026-12-05, pre-merge). The merged full set read `3 / 2` in the same test (smaller pool from `--max-num-batched-tokens 4352` and B4 on; not separated).
- **Restore correctness with E078 (chunk 1088, two rounds):** full load `4,352 / 4,352` tokens, `32 / 32` generated tokens identical, KL max `2.1e-5` and `1.1e-4` vs recompute. Tail load `13,056 / 15,232` tokens before E084 B4 (not re-measured with B4).

## Experiments

| Id | Question | Outcome | Deciding numbers |
|---|---|---|---|
| **E059** | Uncensored switch: per-request direction removal at six GDN attention outputs with published direction file | Trial second name (a = 1.5, via E079 code); missed quality gate | keyword refusal en 0.900 → 0.010 (n 100), zh 0.700 → 0.017 (n 60); chat KL(top-5) 0.1395 vs floor 0.0169; E059 card |
| **E065** | Bring-up and port of Qwen3.8-27B set to PR #71659 | Adopted: E065a, E045–E047, E058<br>Not adopted: E006a/b/c, E043, E044<br>N/A or upstream: E003, E005, E031, E042, E052, E053 | step ladder rows 1–2 |
| **E065b** | DFlash2 instead of MTP | Measured, not in production | E065b card; typev2 table |
| **E066** | Async PLE row reader | Adopted | E066 card |
| **E067** | Skinny-M BF16 dense GEMM | Adopted | 9.02 → 8.34&nbsp;ms |
| **E068** | MoE small-M C1–C3 | Not adopted | E068 card |
| **E069** | Same-server nondeterminism | Cause found (MoE alignment); DET_ALIGN kept as test tool (−18 to −23% speed) | noise section |
| **E070** | Fused small-M MoE | Adopted | E071 card A/B |
| **E071** | HC ops in GEMM epilogues | Adopted | E071 card A/B |
| **E072** | PLE overlap; RAM row cache | Overlap adopted; RAM cache not adopted | E066 &amp; E072 cards |
| **E074** | Fused MoE round 2 | Adopted with cap 32 | inside spread |
| **E075** | L2 warm during all-reduce | Not adopted | inside spread |
| **E077** | Qwen4 serving parity | Adopted | 35/35, 8/8 |
| **E078** | LMCache on new KV group API | Adopted | correctness above |
| **E080** | Decode-step idle parts | Adopted | 7.78 → 7.58&nbsp;ms *(means of 2)* |
| **E081** | Fused MoE round 3 | Adopted | 7.60 → 7.47&nbsp;ms *(means of 2)* |
| **E083** | Agent-turn latency | Adopted *(all 4 parts)* | turn table |
| **E084** | Retained-state eviction B3, last boundary state B4 | Adopted | fill test |
| **E085** | Failed LMCache restores | Adopted *(relock + recompute policy)* | 2/36 → 0/36 |
| **E091** | E070 retried nvcc per layer after failed build | Fixed in series (12-05); prod build already has libcudart.so link | nvcc runs 41 → 1 on failing stub; E091 card |
| **E100** | Fused MoE round 4: mf6_fused at M ≤ 8 | Bit 32 adopted (v2); bits 1, 2, 4, 8, 16, 64 not adopted | 40 layers M=1 ~−3%, M=4 −2.1% *(microbench)*; E100 card |
| **E105** | DFlash2 vs MTP after lossless changes; levers found along the way | DFlash2 trails MTP 3.8–5.1% (not adopted)<br>Adopted (v2): E105c, f, g, h, i, k, n<br>Not adopted: E105b (tools), d, e, j, l, m | v2 levers table; cards |
| **E106** | AssertionError: Chained block copies at 4 requests | Cause found (shared prefix ending mid-block in one schedule call); guard adopted (v2); a lookahead sub-case it missed, found the same day on the CPU rig, is closed by patch 44 (v2.1, 2026-12-12)<br>Head fix (fitted draft-row correction): adopted (v2.1) | CPU replay 43 chains → 0; engine repro alive 10/10 with guard; E106 card |
| **E106c** | QSA attention tile table for sm_86 | Adopted (v2.1) | ten layers, 10 rows 28.0 → 19.9&nbsp;µs *(microbench)*; E106c card |
| **E106f** | A QSA prefill logits budget that does not fit ends the engine | Adopted (v2.2): the budget is halved instead | engine at 512 MiB, utilization 0.92: failing case 10/10; E106f card |
| **E106g** | Resumed requests ended the engine on E083's inblock guard (4 exits in production, 12-12) | Adopted (v2.2): such a chunk takes one token, off the grid | engine: 0 exits, 4 preemptions per session; CPU: 0 guard errors; E106g card |
| **E106h** | With B4, a computed prompt held about twice its prompt's KV blocks (side blocks LMCache never stores) | Adopted (v2.3): side blocks only where LMCache stores, returned when stored | engine: 92-block prompt 210 → 118 blocks held; CPU: 100 PASS, 0 FAIL; E106h card |

## Not tested

- One machine, one pair of RTX 3090 on PCIe without NVLink, TP2, with P2P through a PCIe switch ([`hardware/pcie-p2p.md`](../../hardware/pcie-p2p.md)). No other GPU, parallel size, NVLink, or CPU root-complex P2P.
- The PLE NVMe-vs-RAM result on a CPU with fewer than 12 cores, on another SSD, or with little free RAM for the page cache.
- One checkpoint (W4A16 routed experts, FP8 PLE table; BF16 table only in the A/B above).
- A vLLM source build of this tree; we ran on the merge base's precompiled library.
- One run per level in most arms; more than 8 concurrent requests; preemption (outside the E106g checks).
- Long-context prefill and decode beyond the turn table and fill test (12-05 tree only; not on this page).
- Output quality on task benchmarks (accuracy) for any patch; quality here is NLL and KL only.
- **v2 (2026-12-11):** levers are lossless by construction (proposal changes under rejection sampling, bit-identical kernels, proven exact head); this page has no NLL or KL comparison for them. Also untested: E105c with a token list other than ours; E105f rebuilt from `ext/` on a GPU.
- **v2.1 (2026-12-12):** no NLL or KL comparison either. E106c's tile table is not bit-identical to the default table (card: error against an fp32 reference the same); the head fix changes draft rows only.
- **v2.2 (2026-12-12):** not timed (the two fixes act only where v2.1 ended the engine). E106g's multimodal path on a real engine (CPU only).
- **v2.3 (2026-12-13):** not timed (no change of speed per request expected). E106h with mixed production traffic over days, image prompts on a GPU engine (CPU arms only), and a preemption of a request that has already written output on this build.
