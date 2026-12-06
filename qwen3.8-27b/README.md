# Qwen3.8-27B on 2× RTX 3090

vLLM and LMCache patches for Qwen3.8-27B, a hybrid Gated DeltaNet (GDN) model, served
with a DFlash2 speculative drafter. In our production since 2026-11-04 (E031 and E033 since 2026-11-13, E034 since 2026-11-14,
patch set v2 = E042–E047, E052 and E053 since 2026-11-28, E058 and E059 since 2026-11-29, E062 since 2026-12-02).

Agents start at [AGENTS.md](../AGENTS.md). Every experiment behind these patches:
[results](results/README.md); where a decode step's time goes:
[step-anatomy](results/step-anatomy.md).

## Scope: one model, one rig

These patches are designed for this one model on this one machine and make no attempt
at generality.

- Model: Qwen3.8-27B (48 GDN layers + 16 full-attention layers), AWQ-INT4, with the
  DFlash2 W4A16 drafter (5 sliding-window layers, 7 speculative tokens).
- Machine: 2× RTX 3090 (sm86), tensor parallel 2.

The design choices follow from that setup:

- E003 exists because the 3090 lacks native fp8 and our drafter runs on Triton.
- E005's group size 16 is chosen for layer counts 48 / 16 / 5.
- E006 is tuned for the `in_proj_ba` shape of this model during spec decode (M ≤ 16,
  N = 48, K = 5120), and E006b changes only the Qwen GDN path.
- E014 assumes GDN groups, one attention group and one drafter sliding window.
- E031's copy fix matters because E005 makes GDN state and attention/drafter KV share one
  allocation per layer slot; its lookup change covers the DFlash sliding-window drafter.
- E042, E044 and E045 change the DFlash2 drafter's path: its non-causal 2,048-token
  sliding-window attention with 8 queries per request, its lm_head shared with the target,
  its token pick across two TP ranks.
- E043's 80 thread blocks are chosen for the 3090's 82 SMs; E053's rule covers the sizes we
  measured on this model's layers (M ≤ 8, N 3,584–17,408, K 1,024–17,408, group 32).
- E052 uses private fields of FlashInfer 0.7.2.post1; its candidate range per request is
  the number of draft tokens per step (7 here).

We test no other model, drafter, GPU, quantization or parallel size, and we do not
support them. To port, use the [port skill](../skills/port-to-your-hardware/SKILL.md): it
gives the method and the constants to re-derive, and the cards describe each change in
enough detail to port it yourself.

## Index

| Engine | Folder | Patches | Tested |
|---|---|---|---|
| vLLM 0.33.0 | [`vllm/v0.33.0`](vllm/v0.33.0/README.md) | v1: E003, E005, E006a, E006b, E006c, E031; v2 adds E042, E043, E044, E045, E046, E047, E052, E053; E058; E059 | in our production since 2026-11-04 (E031 since 2026-11-13, v2 since 2026-11-28, E058 and E059 since 2026-11-29) |
| vLLM 0.28.0 | [`vllm/v0.28.0`](vllm/v0.28.0/README.md) | E003 | A/B on 2026-11-03 |
| LMCache 0.5.6 | [`lmcache/v0.5.6`](lmcache/v0.5.6/README.md) | E014, E030, E033, E034, E062, plus kv_probe (test only) | in our production since 2026-11-04 (E030 and E033 since 2026-11-13, E034 since 2026-11-14, E062 since 2026-12-02) |

| Patch | What it does | Switch | Measured on our rig |
|---|---|---|---|
| E003 | Triton attention reads fp8 e4m3 KV on pre-SM89 GPUs (software decode), so the drafter can leave FlashInfer and its per-step CPU sync | `VLLM_TRITON_FP8_SW_DEQUANT=1` | decode step 27.10–27.47 → 21.77–22.10 ms (0.33, greedy) |
| E005 | Forces the hybrid KV cache group size instead of taking the smallest layer count (5 drafter layers) | `VLLM_KV_GROUP_SIZE=16` | KV pool 396,364 → 488,000 tokens (+23.1%) |
| E006a/b/c | Small-M split-K Triton GEMM for GDN `in_proj_ba` during spec decode, dispatched at run time; GDN spec path uses views instead of copies | on when applied; `VLLM_E006_SMALL_M=0` turns E006a/c off | decode step 21.15–21.40 → 19.74–19.91 ms |
| E031 | Prefix-cache hits on a 64-token grid inside the 1600-token block: the drafter's sliding-window group supports fine-grained lookup, and the copy-on-write block copy no longer skips the attention/drafter KV view that shares its start address with the GDN view | `VLLM_E031_SWA_FINE_HITS=1` plus `--prefix-match-unit 64` | agent turns with a fixed system prompt and tools (29.5K tokens): TTFT p50 796 → 230 ms, p90 1,247 → 538 ms; 64-grid hits vs recompute KL 6.7e-4 (concurrency noise floor 9.4e-4) |
| E042 | The DFlash2 drafter's sliding-window Triton attention (non-causal, 8 queries per request) takes the 3D split-KV path; the fp8 scale is loaded once outside the tile loop | `VLLM_TRITON_SWA_3D=1` | per drafter attention layer 128.0 → 21.4 µs (1 request, 4K context); decode step together with E043 18.09–18.24 → 17.88–18.00 ms |
| E043 | E006's small-M GEMM as one wave of 80 thread blocks, with the fp32 reduce and the bf16 store in one Triton kernel | `VLLM_E006_FAST=1` | per call 6.34 → 3.09 µs at M=8 |
| E044 | The drafter gets an NVFP4 copy of the target's lm_head (W4A16 on Marlin on SM86); the target keeps its bf16 lm_head | `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4` | decode step 17.88–18.00 → 16.85–16.98 ms; that A/B's KV pool 489,333 → 470,666 tokens (−18,667). Production v2 reads 466,666, which is 20,000 below v1's 486,666; the other switches were not split out |
| E045 | Draft tokens by local argmax on each TP rank instead of an all-gather of the full logits | `VLLM_DFLASH_LOCAL_ARGMAX=1` | step within run-to-run spread; output bitwise identical |
| E046 | Text-only steps skip the multimodal embedding merge | `VLLM_FAST_TEXT_EMBEDS=1` | no measurable step change; output bitwise identical on text |
| E047 | Prefill steps of at most 256 tokens run GDN through one in-place recurrent Triton kernel | `VLLM_GDN_SHORT_PREFILL_MAX=256` | TTFT for 39 new tokens 54.9 → 30.8 ms; 131 new tokens on a 9,856-token cached prefix 154.4 → 106.2 ms |
| E052 | The target's FlashInfer decode plan is built for every candidate page count before the sequence-length sync, and a GPU kernel selects the matching one | `VLLM_E052_PLAN_NO_WAIT=1` | decode step −0.47 to −0.52 ms at 16K to 128K context; output bitwise identical |
| E053 | Marlin W4A16 GEMMs with M ≤ 8 launch with one block per group of whole output columns (extension library built from `ext/meow_wc/`) | `VLLM_MEOW_MARLIN_WC=1`, `VLLM_MEOW_MARLIN_LIB=<meow_wc.so>` | decode step −0.29 to −0.46 ms at 16K to 128K context |
| E058 | TP rank 0's draft tokens and sampler results are broadcast to the other ranks, so a per-rank difference in the drafter's compiled RMSNorm cannot split the ranks' KV lengths | `VLLM_MEOW_TP_SAMPLE_BCAST=1` | +0.08 ms per step at 1 request; length desyncs 2 in 4 inconsistent-cache runs without it, 0 with it; reported as vllm-project/vllm#70528 |
| E059 | Per-request removal of one refusal direction from every residual-stream write (x − a·r(rᵀx)), so one process serves a normal and an uncensored model name; direction file in [`vllm/v0.33.0/directions/`](vllm/v0.33.0/directions/) | `VLLM_MEOW_ABL_VEC=<file>`, then `vllm_xargs {"meow_abl": a}` per request | judge-rated refusal, English harmful (n 100) 91% → 12%; harmless KL(top-20) 0.0048; +0.28 to +0.33 ms per step with the switch loaded |
| E014 | LMCache stores GDN and drafter state only at checkpoint chunks; attention KV is stored for every chunk | `LMCACHE_MEOW_CKPT_K=4` | L2 bytes −43% on our workload |
| E033 | LMCache lookups count the chunks vLLM already holds without loading or locking them, and vLLM waits a few ms for the lookup answer instead of two scheduler steps | `LMCACHE_MEOW_LOCAL_SKIP=1` (server and vLLM), `LMCACHE_MEOW_LOOKUP_WAIT_MS=5` (vLLM) | request after a 10K-token store 152 → 66 ms and 433 → 0 MB read; 4 parallel agent chains: logged lookup 396 → 31 ms, TTFT p90 5.5 → 4.1 s |
| E034 | LMCache keeps stored chunks in L1 (`--l2-store-policy default`); a failed L1 allocation evicts unlocked objects at once and retries, and a reservation that still fails shortens the hit to an earlier checkpoint instead of dropping it to 0 | `LMCACHE_MEOW_RESERVE_FALLBACK=1`, `LMCACHE_MEOW_SYNC_EVICT=1` (server) | after vLLM drops a 10K-token prefix: 433.4 MB disk read, 372-390 ms -> 0 MB, 300-307 ms; 1 GB L1 stress: hits dropped to 0 twice upstream, never with E034 |
| E062 | Backport of upstream LMCache #5938: the connector delays freeing a finished request's blocks only when a store was scheduled for it, so a request that only loaded KV no longer reaches vLLM's scheduler as both loaded and stored, which tripped a scheduler assert when its load failed or was aborted | none (on when applied) | fault-injected test: unpatched engine died at the 1st failed load and at the 2nd aborted load; patched 0 deaths in 6 failed and 80 aborted loads; decode step 16.08 → 16.07 ms (production, median) |

With the switch unset, E003, E005, E014, E031, E033, E034, E042–E047, E052, E053, E058 and E059 leave
upstream behaviour unchanged. E062 has no switch: it is upstream LMCache's own fix, backported. Patch set v2 also sets upstream's own `VLLM_GDN_DECODE_KERNEL=triton`.
The v2 switch lines in the table plus that one are the ten v2 switches (E053 contributes two variables); E058 adds an eleventh on 2026-11-29.

Decode step of the whole set, greedy, 1 request, short prompt, LMCache off, 2026-11-28,
Ryzen 9 5900X, GPU0/1 at a 300 W limit. The chart labels 25.1 ms and 15.8 ms are the fastest
run (minimum wall step time, to 0.1 ms). Six-run ranges: 25.11–26.03 ms unpatched,
18.25–18.29 ms with v1 (repeat arm the same window 18.25–18.31 ms), 15.81–15.84 ms with v2.
Medians of those six runs: 25.42 ms, 18.27 ms, and 15.83 ms.
At 16K / 64K / 128K the same day: 26.01 / 27.92 / 29.11 ms unpatched, 19.47 / 20.98 / 22.95 ms
with v1, 16.56 / 18.09 / 20.10 ms with v2.
Decode tok/s per stream (typev2, mean of 2 repeats): +57–65% at 1 stream and +29–44% at 4 streams.
Aggregate tok/s of the 4-stream batch, time to first token included: +18–41%.
KV pool, start-log tokens: 393,229 unpatched, 486,666 with v1, 466,666 with v2 (+18.7% vs unpatched).
v2 output is not bitwise identical to v1: KL 4.71e-4 over 1,125 tokens (top-1 99.56%, test instance)
and 4.42e-4 over 915 tokens (99.45%, live instance).
E041 is not in v2. kv_probe was not run on v2. More than 4 concurrent requests and preemption
were not measured. The same comparison is in the repo landing page and in vllm-hybrid-mamba-notes.

## Test rig

| | |
|---|---|
| GPUs | 2× RTX 3090 (sm86), tensor parallel 2 over PCIe, GPU0/1 at a 300 W limit (250 W for every measurement dated before 2026-11-17) |
| GPU interconnect | No NVLink bridge; peer-to-peer over a PCIe Gen4 switch (`nvidia-smi topo` PXB, P2P OK) with NVIDIA's open kernel modules and the GeForce P2P patch ([hardware/pcie-p2p.md](../hardware/pcie-p2p.md)) |
| GPU unlock | GPU0/1 run with the GeForce half-rate FP16/BF16-with-FP32-accumulate tensor mode unlocked by the [gpu-unlock](https://github.com/Zagitta/gpu-unlock) kernel module: first on 2026-11-17, continuously since 2026-11-21; every measurement dated before 2026-11-17 is locked. Its A/B: `results/README.md`, Dead ends, last paragraph |
| CPU | Ryzen 9 5900X (Ryzen 5 5600 for every measurement dated before 2026-11-17) |
| Target | Qwen3.8-27B-AWQ-INT4: 48 GDN layers + 16 attention layers, `--attention-backend FLASHINFER` |
| Drafter | DFlash2-W4A16-GPTQ (5 sliding-window layers), `method=dflash`, 7 speculative tokens, `attention_backend=TRITON_ATTN` |
| vLLM flags | `--kv-cache-dtype fp8 --block-size 1600 --mamba-ssm-cache-dtype bfloat16 --max-num-seqs 4 --max-num-batched-tokens 2048 --enable-prefix-caching`; since 2026-11-13 also `--prefix-match-unit 64` (E031) |
| LMCache | multiprocess server via `LMCacheMPConnector` (`kv_both`), `--chunk-size 1600 --engine-type default --separate-object-groups` |
| Stack (0.33) | torch 2.14.0+cu132, Triton 3.8.0, FlashInfer 0.7.2.post1 |

Measurements are single runs or short repeated runs on this one rig, under the dates in
each card. The cards give ranges, not means.

## Checked on 2026-11-07

- Every series applies with zero fuzz to its upstream tag (`scripts/check-upstream.sh`:
  vLLM v0.33.0, v0.28.0, LMCache v0.5.6).
- Applying the series to the released package files gives the files our production
  engine runs, byte for byte (vLLM 0.33.0 PyPI wheel, 7 files; LMCache 0.5.6 built from
  the PyPI sdist, 2 files).

## Checked on 2026-11-28

- The vLLM v0.33.0 series (14 patches) applies with zero fuzz to its upstream tag
  (`scripts/check-upstream.sh`).
- Applying that series to the files of the vLLM 0.33.0 PyPI wheel gives the files our
  production engine runs, byte for byte (23 files).
- `ext/meow_wc/`: `fetch_sources.sh` and `make_wc.py` reproduce the three source files our
  production library was built from (sha256 in `SHA256SUMS`). A library rebuilt with
  `build.sh` loads in torch; its sha256 differs from the production one and it was not run
  on a GPU.
- Comparison method that day: unpatched 0.33.0, v1, and v2 on one test instance, LMCache off,
  frozen prompts. The same v1 build on the live instance differed from the test instance
  (KL 4.52e-4 over 973 tokens, top-1 agreement 99.38%, step 18.08 ms vs 18.27 ms). Versions
  are compared on one kind of instance. Six unit groups (E042, E043, E044, E047, E052, E053)
  passed on the v2 tree. kv_probe was not run on v2.

## Checked on 2026-12-06

- E059 added to the vLLM v0.33.0 series (16 patches); `scripts/check-upstream.sh` 16/16 OK.
  The 16 patches applied to the files of the vLLM 0.33.0 PyPI wheel equal the files of our E059
  commit, from which the 2026-11-29 production tree was built (29 files compared, 0 differ),
  after the comment rewrites of 2026-11-29 and two E059 comment lines (an internal project name
  removed).

## Upstream changes related to our patches (pages read 2026-11-28)

Our series target vLLM v0.33.0 and LMCache v0.5.6. Newer upstream code exists; none of it
was applied or measured here, and our patches were not checked against it.

- vLLM v0.34.0 was released on 16 Nov and is the latest release
  ([v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)).
- [vllm#68533](https://github.com/vllm-project/vllm/pull/68533), merged to `main` on
  2026-11-19 (after v0.34.0): KV cache groups are no longer sized from draft-only
  sliding-window buckets ("the target's full-attention layers no longer get padding
  layers"). This is the problem E005 works around with `VLLM_KV_GROUP_SIZE`.
- [vllm#64368](https://github.com/vllm-project/vllm/pull/64368), in v0.34.0:
  `draft_lm_head_quantization` extended to DSpark drafters ("so far was limited to EAGLE and
  MTP"). E044 does this for the DFlash2 drafter; whether v0.34.0 covers DFlash2 was not
  checked.
- LMCache: the latest release on the releases page is v0.5.9rc2 (28 Nov).
  [LMCache#5383](https://github.com/LMCache/LMCache/pull/5383) (merged to `dev` 2026-10-17,
  before the v0.5.6 release; whether v0.5.6 contains it was not checked) skips lookup and
  prefetch of the APC-covered prefix, which is related to E033's local skip. [LMCache#6428](https://github.com/LMCache/LMCache/pull/6428) (merged to `dev`
  2026-11-11) keeps prefetched keys in L1 under the default policy, which overlaps the
  retention half of E034. Which release each PR is in was not read.
  [LMCache#5938](https://github.com/LMCache/LMCache/pull/5938) (merged as `752e01f`) is in
  the PyPI wheel 0.5.9rc3 (read 2026-12-02); E062 backports it to 0.5.6.

Field notes on the same model and rig (version matrix, failure modes):
[vllm-hybrid-mamba-notes](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes).
