# Qwen4-35B-A3B results

Every number below was recounted on 2026-12-05 from the raw result files of the run it names
(sweep and bench JSON, Prometheus counters, engine and LMCache logs). The v2 section (added
2026-12-11) takes its whole-stack tables from one window of 2026-12-11 and its lever rows from the
run records of the 2026-12-10/11 windows named in the cards. Rig and flags:
[model README](../README.md#test-rig). Patch cards:
[vLLM](../vllm/pr71659-23ead69/README.md), [LMCache](../lmcache/v0.5.6/README.md).

Conventions on this page:

- "Aggregate tok/s at 1/2/4/8" is the sweep over the six bench prompts of the third-party repo
  named below (512 generated tokens each, temperature 0, thinking off). Level n runs
  ceil(6/n) rounds so every level covers all six prompts. One run per level unless stated.
- "Step at 1 request" = 1000 × (1 + accepted draft tokens per step) / per-stream decode tok/s, from
  the 1-request level of the sweep (decode only; time to first token excluded).
- Same-config repeats in one window differ by up to about ±5% per level; we treat smaller
  differences as not separated.
- All runs: one machine, one pair of RTX 3090 on PCIe (no NVLink), vLLM PR #71659 tree. The
  measured trees also held E059, published since 2026-12-06 as patch 27, switched off in every
  run here. Our production tree also carries research code we do not publish (E079: direction
  files with several candidate sets, activation capture, norm-preserving and rank-k rows); it
  was not switched on in any run here.

## v2 against v1 (2026-12-11, one window)

v1 = our production from 2026-12-05 to 2026-12-11 (27 patches; MTP 3 drafts at 1–2 requests and 2
from 3 up, greedy drafts with local argmax); v2 = production since 2026-12-11 (43 patches, switches
in the [model README](../README.md#production-environment-switches); MTP 4 drafts at 1–2 requests
and 2 from 3 up, probabilistic drafts, block verification). Both on the production model folder
(Qwen's 2026-12-07 MTP weights), in one window (2026-12-11, 06:15–06:45, v1 first, each a fresh
engine), with no unpublished code switched on and the same test LMCache server pair for both. One
run per version. The machine carried its usual other work: 1-minute load about 8–18.

**Sampled replay of our own traffic** (41 agent requests at their own sampling settings, not
published; 1 request at a time, no added load). This and typev2 are the v2-vs-v1 comparison.

| Arm | decode tok/s | step | accepted / step | 1-minute load at start |
|---|---|---|---|---|
| v1 | 339.7 | 8.56 ms | 1.919 | 8.4 |
| v2 | **387.9** (+14.2%) | **8.24 ms** | **2.211** | 18.6 |

Decode tok/s = (output tokens − 1 per request) / decode time; step = decode time / steps.

**Sweep over the six bench prompts at temperature 0** (conventions above; the 2026-12-05 method):

| Arm | 1 | 2 | 4 | 8 | per-stream at 1 | accepted / step at 1 | step at 1 |
|---|---|---|---|---|---|---|---|
| v1 | 322.3 | 488.5 | 781.1 | 1,171.2 | 335.85 | 1.714 | 8.08 ms |
| v2 | 340.1 | 481.0 | 817.5 | 1,171.2 | 362.68 | 1.679 | 7.39 ms |

This sweep undersells v2: at temperature 0 its probabilistic drafts give back their acceptance gain
(E105g card: temperature-0 requests lose about 10% against greedy drafts on the same build;
accepted per step at 2/4/8 requests 1.586 / 1.333 / 1.324 for v1, 1.628 / 1.269 / 1.202 for v2).

**KV pool** on the production engine (start log, 262,144-token context limit): v1 584,403 tokens,
v2 561,182 tokens.

**typev2** (256 max tokens, temperature 0, mean of 2 repeats in one run; aggregate tok/s at 1 / 4 / 8
streams):

| Type | v1 c1 / c4 / c8 | v2 c1 / c4 / c8 | v2 vs v1 |
|---|---|---|---|
| numeric | 443.8 / 1,090.5 / 1,702.7 | 572.4 / 1,171.8 / 1,869.5 | +29.0% / +7.4% / +9.8% |
| code | 353.2 / 800.2 / 1,309.1 | 411.5 / 863.9 / 1,398.3 | +16.5% / +8.0% / +6.8% |
| prose | 240.2 / 675.3 / 1,055.2 | 245.5 / 683.6 / 1,093.2 | +2.2% / +1.2% / +3.6% |
| mixed | 291.5 / 777.8 / 1,234.8 | 306.2 / 798.7 / 1,225.7 | +5.0% / +2.7% / −0.7% |
| realjob | 234.1 / 481.1 / 748.9 | 239.9 / 504.2 / 706.6 | +2.5% / +4.8% / −5.6% |
| chitchat | 130.2 / 389.5 / 633.0 | 118.8 / 343.0 / 568.3 | −8.8% / −11.9% / −10.2% |

In other windows the same build's chitchat and realjob cells moved by up to about 30% between
repeat runs, code and numeric by under 3%: in one run, chitchat and realjob do not separate the
two versions.

**Long prompts** (1 request, server-default sampling, output length forced; decode tok/s):

| Prompt (tokens) | v1 1K / 4K / 8K out | v2 1K / 4K / 8K out | v2 vs v1 |
|---|---|---|---|
| 16,374 | 300.0 / 319.7 / 333.0 | 332.0 / 387.1 / 371.8 | +10.7% / +21.1% / +11.6% |
| 65,526 | 317.3 / 355.2 / 360.4 | 384.5 / 347.2 / 425.3 | +21.2% / −2.3% / +18.0% |
| 131,062 | 331.3 / 353.7 / 379.4 | 377.3 / 361.6 / 419.0 | +13.9% / +2.2% / +10.5% |
| 253,885 | 349.7 / 352.3 / 348.0 | 355.1 / 395.7 / 429.0 | +1.5% / +12.3% / +23.3% |

Single decode cells moved by up to about 20% between repeat runs in other windows: read the rows,
not one cell. Time to first token in this run: v1 1.53–1.60 / 6.40–6.52 / 13.19–13.34 /
27.18–27.46 s, v2 1.59–1.76 / 6.59–6.96 / 13.56–13.88 / 28.13–28.92 s for the four prompt
sizes (v1 9,245–10,680 prompt tok/s, v2 8,778–10,329). In repeat runs in other windows the two
were within 2%; this is one run, and we claim no prefill difference either way.

**Under CPU load** (replay above; busy-loop processes on the 24 hardware threads next to the engine):

| Added load | v1 tok/s / step / accepted | v2 tok/s / step / accepted | v2 vs v1 |
|---|---|---|---|
| none | 339.7 / 8.56 ms / 1.919 | 387.9 / 8.24 ms / 2.211 | +14.2% |
| 24 at nice 19 | 326.8 / 8.80 ms / 1.889 | 394.3 / 8.47 ms / 2.355 | +20.6% |
| 12 at nice 0 | 320.3 / 8.75 ms / 1.812 | 387.2 / 8.47 ms / 2.289 | +20.9% |
| 24 at nice 0 | 281.4 / 10.31 ms / 1.913 | 319.5 / 10.32 ms / 2.311 | +13.5% |

24 processes at nice 19 or 12 at normal priority cost each version 2–3% in step time; 24 at normal
priority cost 20% (v1) and 25% (v2), and there v2's step equals v1's: its lead then comes from
accepted tokens per step alone.

### v2 levers, measured one at a time (2026-12-10 and 12-11)

Each row is an A/B in one window on the stack built up to that lever, one request, our sampled
replay of 81 agent requests (not published); details and the windows' spreads in each card.

| Lever | Patch | Effect at 1 request |
|---|---|---|
| 64K pruned draft head | E105c | step −0.35 ms, about +4% tok/s |
| GDN verify kernel split over CTAs | E105f | step 8.20 → 8.07 ms, +1.4% |
| probabilistic drafts cut to top-k / top-p, two kernels | E105g | 344.5 → 360.1 tok/s (+4.5%), accepted per step +9.6% (first version) |
| 4 drafts at 1 request (speculative config) | — | 360.1 → 371.2 tok/s (one run), 368.9 in a second window |
| exact-candidate target head | E105h | step 8.65 → 8.41 ms, 375.3 → 388.5 tok/s (+3.5%) |
| MTP input projections replicated | E105i | step −0.2 ms, 381.6 → 390.9 tok/s |
| draft top-K 32 per rank | E105g | step −0.14 ms, paired acceptance ratio 1.000 |
| IPC all-gather | E105k | step 8.21 → 8.19 ms (inside the spread), NCCL kernels per step 7 → 0 |
| all-reduce fused into combine + norm | E105n | step −0.14 / −0.12 ms (two pairs), bit-identical |
| fused MoE round 4, bit 32 | E100 | not timed alone in the engine (microbench about −2 to −3% of the MoE block at M ≤ 4) |
| CoW guard | E106 | step 8.13–8.19 ms with, 8.18 ms without |

## Speed against the baselines (2026-12-05, one window, one run per level)

| Arm | 1 | 2 | 4 | 8 | per-stream at 1 | accepted / step | step at 1 | KV pool (tokens) |
|---|---|---|---|---|---|---|---|---|
| True baseline: PR tree, no patches, MTP off, NCCL P2P off, no custom all-reduce, upstream PLE disk read | 125.13 | 222.25 | 387.09 | 630.67 | 126.21 | – | 7.92 ms | 545,961 |
| Third-party README settings: as above with MTP 1 | 173.14 | 293.13 | 523.65 | 779.44 | 176.82 | 0.782 | 10.08 ms | 397,280 |
| Our vLLM set, MTP 2, no LMCache | 267.48 | 450.94 | 722.92 | 1,124.23 | 284.86 | 1.134 | 7.49 ms | 552,303 |
| Our full set: vLLM + LMCache (production config) | 281.95 | 457.75 | 741.43 | 1,130.30 | 290.16 | 1.174 | 7.49 ms | 597,328 |

Aggregate tok/s at 1/2/4/8 requests; `--max-model-len 262144` in all four arms. Full set over the
true baseline: 2.25× / 2.06× / 1.92× / 1.79×; over the third-party settings: 1.63× / 1.56× /
1.42× / 1.45×. The baseline's step is shorter because it drafts nothing (one token per step); per
request it is the slowest. "Third-party README settings" are those of
github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090 for a pair without NVLink, run on our machine.

KV pool: 597,328 tokens with a 262,144-token context limit, `--gpu-memory-utilization 0.92`,
BF16 KV, MTP 2, LMCache attached and `--max-num-batched-tokens 4352` (start-log reading). The
same set without LMCache and without that flag read 552,303. In an earlier A/B on the tree
before the merge (2026-12-05, two runs each, means), FP8 KV grew the pool from 343,188 to 563,055
tokens but ran 248.3 / 409.6 / 681.1 / 977.1 against 263.1 / 442.6 / 739.3 / 1,071.0 tok/s
(−5.6 / −7.5 / −7.9 / −8.8%), so we run BF16 KV.

## Step time at one request, by stage

Each row is one arm of one window (2026-12-04 and 12-05); rows from different windows are not an
A/B. MTP 1 rows draft one token, MTP 2 rows two.

| Stage | Step at 1 request | Runs |
|---|---|---|
| PR tree, MTP 1, all switches off, PLE table on the slower NVMe | 9.66 ms | 1 |
| + E058, E046, E047 (256), E045, upstream NVFP4 MTP lm_head | 8.33 ms | 1 |
| MTP 2, + E066 async PLE read, PLE table on the faster NVMe | 9.02 ms | 1 |
| + E067 dense GEMM | 8.34 ms | 1 |
| + E070 fused MoE (cap 16), E071 epilogues, E072 overlap (same window base: 8.48 / 8.43) | 7.66 / 7.68 ms | 2 |
| E074 fused MoE v2 (cap 32) + E080 | 7.61 / 7.59 ms | 2 |
| + E081 fused MoE v3 | 7.47 / 7.48 ms | 2 |
| Merged set, no LMCache / with LMCache | 7.49 / 7.49 ms | 1 + 1 |

The first two rows measured only the first bench prompt (code) at 1 request; later rows cover all
six. Correction, 2026-12-05: our notes had 7.9 ms and 7.66 ms for rows 5 and 7; those divided by
aggregate tok/s, which includes time to first token. On the aggregate basis rows 5, 7 and 8 read
7.89, 7.66 and 7.98 / 7.71 ms.

## Per prompt type (typev2), against the Qwen3.8-27B (2026-12-05)

The typev2 suite ([method](../../skills/measurement/references/typev2-method.md)), 256 max
tokens, 2 repeats, temperature 0. n1 = decode tok/s of one stream; n4 = aggregate tok/s of 4
streams. `*` = the arm's stream gave no content timing, so aggregate tok/s including time to first
token stands in for n1.

| Type | 27B patch set v2, DFlash2 K=7 (2026-11-28) n1 / n4 | 35B true baseline (MTP off) n1 / n4 | 35B DFlash2 K=7, E066 + E067 only n1 / n4 | 35B full set, MTP 2 n1 / n4 |
|---|---|---|---|---|
| numeric | 507.4 / 1,088.1 | 124.7* / 396.9 | 602.1* / 1,634.8 | 329.1 / 929.1 |
| code | 434.4 / 670.4 | 124.1* / 393.9 | 281.1* / 780.2 | 334.5 / 774.7 |
| realjob | 281.6 / 252.4 | 103.8* / 264.0 | 203.7* / 453.8 | 291.7 / 501.7 |
| mixed | 164.7 / 419.9 | 123.5* / 393.8 | 258.1* / 661.7 | 299.6 / 787.6 |
| prose | 129.6 / 285.8 | 124.2* / 399.3 | 267.2* / 626.4 | 260.2 / 693.1 |
| chitchat | 106.2 / 202.8 | 114.2* / 344.2 | 224.5* / 524.0 | 238.1 / 473.3 |

- The 35B full set is faster than the 27B on prose, mixed, chitchat and realjob at both levels,
  and slower on numeric and on code at 1 stream. Its code outputs stopped at 86–87 tokens (EOS).
- The DFlash2 column carries neither E070–E081 nor LMCache, and its drafter is the public one,
  not trained on our traffic; it is not a like-for-like comparison with the full set.
- Correction 2026-12-05: the DFlash2 chitchat n1 cell first read 146.9, an average of one
  stream's decode value and the other repeat's aggregate stand-in; 224.5* is the aggregate for both repeats.
- realjob and chitchat use our own records (see the method page), so those two rows are not
  reproducible outside our machine.

## PLE table: FP8 vs the official BF16 table, warm and cold page cache (2026-12-05)

Same full set; only the PLE table file differs (FP8 20.48 GB, BF16 about 41 GB, both on the faster
NVMe). Order FP8, BF16, BF16, FP8, then the cold arms (both tables evicted from the page cache
right before the arm). Aggregate tok/s at 1/2/4/8:

| Arm | 1 | 2 | 4 | 8 | per-stream at 1 | accepted / step |
|---|---|---|---|---|---|---|
| FP8, run 1 | 287.6 | 476.9 | 742.8 | 1,114.4 | 295.7 | 1.201 |
| BF16, run 1 | 283.2 | 462.8 | 732.8 | 1,094.0 | 290.9 | 1.194 |
| BF16, run 2 | 283.1 | 452.9 | 727.6 | 1,138.8 | 291.4 | 1.189 |
| FP8, run 2 | 284.8 | 485.3 | 738.6 | 1,148.7 | 292.3 | 1.180 |
| FP8, cold | 287.1 | 463.4 | 744.8 | 1,091.1 | 296.0 | 1.234 |
| BF16, cold | 285.2 | 467.3 | 727.0 | 1,128.4 | 293.2 | 1.216 |

Quality: teacher-forced top-5 logprobs on frozen token ids (885 tokens of the bench passages, 7,300
tokens of 48 chat replies), each table on two separate server starts with E069's DET_ALIGN on.
KL(top-5) against the first FP8 start:

| Arm | bench KL | bench top-1 | chat KL | chat top-1 | bench NLL | chat NLL |
|---|---|---|---|---|---|---|
| FP8, second start (the rerun floor) | 0.00662 | 0.9661 | 0.02596 | 0.9562 | 0.9756 | 0.1949 |
| BF16, first start | 0.00783 | 0.9650 | 0.02717 | 0.9527 | 0.9764 | 0.2015 |
| BF16, second start | 0.00851 | 0.9638 | 0.02660 | 0.9552 | 0.9867 | 0.1992 |

FP8 first start: bench NLL 0.9803, chat NLL 0.1965. BF16 second start against BF16 first start:
bench KL 0.00801, chat KL 0.01414. Reading: speed and quality differences between the two tables
are inside the same-table rerun spread, and cold-cache arms run at the warm speed (short prompts,
1–8 requests). We run the FP8 table.

## Run-to-run noise on this MoE model

- Same server, same request sent alone three times, greedy, 14 items, 560 prompt positions
  (2026-12-04): 0 of 560 positions bit-equal between repeats, KL(top-5) mean 6.13e-2 and 5.59e-2,
  generations identical 0/14 and 1/14. With E069's `VLLM_MEOW_MOE_DET_ALIGN=1`: 560/560, KL 0,
  14/14. Cause: upstream Marlin MoE alignment places routes with an atomic counter (E069 card).
- Between two server starts with DET_ALIGN on (table above): chat KL(top-5) 0.026 (FP8) and 0.014
  (BF16).
- For scale, the Qwen3.8-27B noise levels on the [AGENTS page](../../AGENTS.md#how-patches-are-checked)
  are 1.72e-4 and 4.48e-4 (KL over the top-20 decode logits). That is a different tool and metric,
  so only the orders of magnitude compare: on this MoE model a patch's quality check needs its
  own rerun floor, measured with the same tool, and repeats.

## PLE table on NVMe vs in RAM (2026-12-05, two runs per arm)

Full vLLM set, LMCache off; only the PLE read path differs. Aggregate tok/s at 1/2/4/8:

| PLE read | run 1 | run 2 |
|---|---|---|
| NVMe, E066 + E072 overlap | 268.9 / 463.4 / 734.8 / 1,067.9 | 276.1 / 433.8 / 731.6 / 1,072.5 |
| NVMe, same, page cache dropped before the start | 275.8 / 453.4 / 723.9 / 1,041.1 | – |
| Pinned host RAM (upstream `cpu_offload`; about 10.2 GiB per rank by our reading of the code) | 273.8 / 452.6 / 755.1 / 1,065.7 | 274.2 / 463.7 / 747.8 / 1,054.7 |

Inside the run spread. Reading the rows from NVMe with the read hidden behind layer 0 (E072)
runs at the RAM speed and leaves that RAM free (estimate, not measured: 2 × 10.2 GiB).

## Agent turns: a short turn on a long cached history (2026-12-05)

Server time to first token, median of 3, for +50 and +200 new tokens on a cached parent of 16K /
64K / 128K tokens, LMCache attached:

| Config | 16K +50 | 16K +200 | 64K +50 | 64K +200 | 128K +50 | 128K +200 |
|---|---|---|---|---|---|---|
| vLLM set before E083/E084, no prefill graph list | 124 ms | 126 | 160 | 166 | 121 | 295 |
| + E083 `lmcgate` | 116 | 121 | 142 | 143 | 179 | 188 |
| + prefill graph list, `tokmemo`, `lmcgate` | 46 | 53 | 57 | 75 | 71 | 121 |
| + `inblock` | 42 | 53 | 51 | 55 | 65 | 117 |
| + `--max-num-batched-tokens 4352` | 45 | 53 | 52 | 54 | 66 | 123 |
| Merged full set, 4 replicate runs (min–max of the medians) | 43–45 | 54–61 | 50–54 | 54–59 | 62–67 | 69–73 |

"Prefill graph list" is upstream's `--compilation-config
'{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,128,256,512]}'`.
The first five rows ran in one window on the vLLM tree before the merge; the last row on the
merged tree, where its 128K +200 cell is lower than in the separate run (69–73 vs 117–123 ms);
we did not examine why.

## Long conversations with LMCache: failed restores (E085) and resident agents (E084)

- 6 agents × 140,000-token prefixes × 6 rounds, 36 concurrent restores from LMCache, one run per
  arm: without E085, 2 of 36 requests failed (LMCache "Some keys not found during retrieve!" 4,
  vLLM retrieve errors 4, internal errors 2). With E085 and `kv_load_failure_policy: recompute`:
  0 of 36. Merged full set: 0 of 36.
- Fill test, unique-prefix agents added one by one, retention 4352: largest number of agents held
  fully on the GPU, at 140K / 180K tokens each: control 3 / 2, with E084 B3 4 / 3 (2026-12-05,
  before the merge). The merged full set read 3 / 2 in the same test; it has a smaller pool
  (`--max-num-batched-tokens 4352`) and B4 on; not separated.
- Restore correctness with E078 (chunk 1088, two rounds): full load 4,352 of 4,352 tokens,
  32 of 32 generated tokens identical, KL max 2.1e-5 and 1.1e-4 against a recompute. Tail load
  13,056 of 15,232 tokens before E084 B4; not re-measured with B4.

## Experiments

| Id | Question | Outcome | Deciding numbers |
|---|---|---|---|
| E059 | Uncensored switch: the 27B's per-request direction removal at six GDN attention outputs, with a published direction file | in production as a trial second name (a = 1.5, through our E079 code); did not pass our quality gate | keyword refusal en 0.900 → 0.010 (n 100), zh 0.700 → 0.017 (n 60); chat KL(top-5) 0.1395 against a floor of 0.0169; E059 card |
| E065 | Bring-up and port of the Qwen3.8-27B set to PR #71659 | adopted: E065a, E045, E046, E047, E058; not adopted: E006a/b/c, E043 (no gain, side-stream overlap upstream), E044 (DFlash only); not ported (not applicable to this model or already upstream): E003, E005, E031, E042, E052, E053 | step ladder rows 1–2 |
| E065b | DFlash2 instead of MTP | measured, not in production | E065b card; typev2 table |
| E066 | Async PLE row reader | adopted | E066 card |
| E067 | Skinny-M BF16 dense GEMM | adopted | 9.02 → 8.34 ms |
| E068 | MoE C1–C3 | not adopted | E068 card |
| E069 | Same-server nondeterminism | cause found (MoE alignment); DET_ALIGN kept as a test tool (−18 to −23% speed) | noise section |
| E070 | Fused small-M MoE | adopted | E071 card A/B |
| E071 | HC ops in GEMM epilogues | adopted | E071 card A/B |
| E072 | PLE overlap; RAM row cache | overlap adopted; cache not adopted | E066 card, E072 card |
| E074 | Fused MoE round 2 | adopted with cap 32 | inside spread |
| E075 | L2 warm during all-reduce | not adopted | inside spread |
| E077 | Qwen4 serving parity | adopted | 35/35, 8/8 |
| E078 | LMCache on the new KV group API | adopted | correctness above |
| E080 | Decode-step idle parts | adopted | 7.78 → 7.58 ms (means of 2) |
| E081 | Fused MoE round 3 | adopted | 7.60 → 7.47 ms (means of 2) |
| E083 | Agent-turn latency | adopted (all four parts) | turn table |
| E084 | Retained-state eviction B3, last boundary state B4 | adopted | fill test |
| E085 | Failed LMCache restores | adopted (relock + recompute policy) | 2/36 → 0/36 |
| E091 | E070 retried nvcc for every layer after a failed build | fixed in the series (2026-12-05); our production build has the `libcudart.so` link and never failed | nvcc runs 41 → 1 on a failing stub; E091 card |
| E100 | Fused MoE round 4: what is left of mf6_fused at M ≤ 8 | bit 32 adopted (v2); bits 1, 2, 4, 8, 16, 64 not adopted | 40 layers M=1 about −3%, M=4 −2.1% (microbench); E100 card |
| E105 | DFlash2 vs MTP after every lossless change; the levers found on the way | DFlash2 trails MTP 3.8–5.1% (not adopted); adopted in v2: E105c, E105f, E105g, E105h, E105i, E105k, E105n; not adopted: E105b (tools), E105d, E105e, E105j, E105l, E105m | v2 levers table; cards |
| E106 | `AssertionError: Chained block copies` at 4 requests | cause found (two requests with a shared prefix ending inside a block in one schedule call); guard adopted (v2) | CPU replay 43 chains → 0; engine repro alive 10/10 with the guard; E106 card |

## Not tested

- One machine, one pair of RTX 3090 on PCIe without NVLink, TP2, with P2P on through a PCIe switch
  ([hardware/pcie-p2p.md](../../hardware/pcie-p2p.md)). No other GPU, no other parallel size, no
  NVLink, no P2P path through a CPU root complex.
- The PLE NVMe-vs-RAM result on a CPU with fewer than 12 cores, on another SSD, or with little free
  RAM for the page cache.
- One checkpoint (W4A16 routed experts, FP8 PLE table; the BF16 table only in the A/B above).
- A vLLM build from source of this tree; we ran it on the merge base's precompiled library.
- One run per level in most arms; more than 8 concurrent requests; preemption.
- Long-context prefill and decode beyond the turn table and the fill test were measured on the
  tree before the merge only, and are not on this page.
- Output quality on tasks (accuracy) for any patch; quality here is NLL and KL only.
- v2 (2026-12-11): its levers are lossless by construction (proposal changes under rejection
  sampling, bit-identical kernels, a proven exact head); this page has no NLL or KL comparison
  for them.
  E105c with a token list other than ours; the E105f library rebuilt from `ext/` on a GPU.
