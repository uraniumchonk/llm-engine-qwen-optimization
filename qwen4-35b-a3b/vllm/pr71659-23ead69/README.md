# vLLM PR #71659 at 23ead69

Upstream: `vllm-project/vllm`, pull request #71659 (Qwen4 support), head commit
`23ead6949b12f5ad82fad7386e4c82a3eebd7c0e` (merge base `40455be`). No vLLM release contained
Qwen4 when we started (2026-12-04), so this folder is named after the PR head instead of a tag;
`UPSTREAM` holds the full commit id and `check-upstream.sh` fetches the files at that commit.
Apply order: [`series`](series). Rig, flags and results: [model README](../../README.md).
Scope: written for Qwen4-35B-A3B (W4A16 experts, FP8 PLE table) with its MTP head on
2× RTX 3090, TP2, PCIe only; no attempt at generality.

We run this tree with the precompiled vLLM library of the merge base (E065a exists for that). In
our production since 2026-12-05 07:47 together with [LMCache 0.5.6](../../lmcache/v0.5.6/README.md).

| Patch | Switch | In production | Files (under `vllm/`) |
|---|---|---|---|
| E065a | none (on when applied) | yes | `_custom_ops.py` |
| E065b | `--speculative-config` method `dflash`; `QWEN4_DFLASH_TAP` (default `mix`) | no (MTP is used) | `model_executor/models/config.py`, `models/qwen4_exp/nvidia/model.py` |
| E006a | `VLLM_E006_SMALL_M=1` | no | new `model_executor/layers/mamba/gdn/small_m_bf16_gemm.py`, `model_executor/layers/linear.py`, `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` |
| E006b | `VLLM_MEOW_GDN_SPEC_VIEWS=1` (Triton route only) | no | `qwen_gdn_linear_attn.py`, `third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` |
| E006c | with E006a | no | `small_m_bf16_gemm.py`, `linear.py`, `qwen_gdn_linear_attn.py` |
| E043 | `VLLM_E006_FAST=1` (with E006a) | no | `small_m_bf16_gemm.py` |
| E044 | `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4` (DFlash2 only) | no | `v1/worker/gpu/spec_decode/dflash/utils.py` |
| E045 | speculative-config `use_local_argmax_reduction: true` | yes | `models/qwen4_exp/nvidia/mtp.py` |
| E046 | `VLLM_FAST_TEXT_EMBEDS=1` | yes | `v1/worker/gpu/mm/encoder_runner.py`, `v1/worker/gpu/model_states/default.py` |
| E047 | `VLLM_GDN_SHORT_PREFILL_MAX=<tokens>` (we use 256) | yes | `qwen_gdn_linear_attn.py`, `fused_sigmoid_gating.py`, `model_executor/warmup/qwen_triton_warmup.py` |
| E058 | `VLLM_MEOW_TP_SAMPLE_BCAST=1` | yes | new `v1/worker/gpu/meow_tp_bcast.py`, `v1/worker/gpu/model_runner.py` |
| E066 | `VLLM_MEOW_PLE_ASYNC=1`, `VLLM_MEOW_PLE_THREADS=<n>` (we use 32), `VLLM_MEOW_PLE_STATS=<steps>` (log only) | yes | new `models/qwen4_exp/nvidia/ple_meow.py`, new `ple_meow_reader.c`, `ngram_embedding.py` |
| E067 | `VLLM_MEOW_DENSE_GEMM=1` | yes | new `model_executor/layers/meow_dense_gemm.py`, new `meow_dense_gemm_plans.py`, `linear.py`, `vocab_parallel_embedding.py` |
| E068 | `VLLM_MEOW_MOE_MARLIN_CFG=<json>` (C1), `VLLM_MEOW_MOE_SMALL_M=<M>` (C2), `VLLM_MEOW_MOE_FUSED_ROUTE=<M>` (C3) | no | new `model_executor/layers/fused_moe/meow_moe.py`, `fused_moe/experts/marlin_moe.py`, `fused_moe/router/fused_topk_router.py`, `linear.py`, `models/qwen4_exp/nvidia/model.py` |
| E069 | `VLLM_MEOW_MOE_DET_ALIGN=1`; `VLLM_MEOW_DET_PROBE=<dir>` | no (test tools) | new `meow_det_probe.py`, `envs.py`, `marlin_moe.py`, `meow_moe.py`, `model.py` |
| E070 | `VLLM_MEOW_MOE_FUSED=<max M>` (we use 32), `VLLM_MEOW_MOE_FUSED_CACHE=<dir>` | yes | new `fused_moe/meow_moefuse.cu`, new `meow_moefuse.py`, `fused_moe/runner/moe_runner.py`, `envs.py`, `compressed_tensors_moe_wna16.py` |
| E071 | `VLLM_MEOW_DENSE_EPI=1` (with E067) | yes | new `model_executor/layers/meow_dense_epi.py`, `meow_dense_gemm.py`, `models/qwen4_exp/nvidia/hyperconnection.py` |
| E072 | `VLLM_MEOW_PLE_OVERLAP=1` (with E066); `VLLM_MEOW_PLE_CACHE_MIB=<MiB>` | overlap yes, cache no | `ple_meow.py`, `ple_meow_reader.c`, `ngram_embedding.py`, `host_staged_embedding.py` |
| E074 | `VLLM_MEOW_MOE_FUSED_V2=1` (with E070) | yes | `meow_moefuse.cu`, `meow_moefuse.py` |
| E075 | `VLLM_MEOW_DENSE_PF=1` (with E067) | no | `meow_dense_gemm.py`, `model.py` |
| E077 | `VLLM_MEOW_QWEN4_THINK=1`, `VLLM_MEOW_QWEN4_EFFORT_MAP=<json>`, `VLLM_MEOW_QWEN4_PREFILL=1` | THINK and PREFILL yes | new `meow_qwen4.py`, `parser/qwen4.py`, `renderers/qwen4.py` |
| E080 | `VLLM_MEOW_GFULL=1` or a list of `skew,argmax,ple_early` | yes (`1`) | new `meow_gfull.py`, new `model_executor/layers/meow_argmax.py`, new `models/qwen4_exp/nvidia/meow_ngram_ctx.py`, `logits_processor.py`, `model_state.py`, `meow_tp_bcast.py`, `model_runner.py` |
| E081 | `VLLM_MEOW_MOE_FUSED_V3=1` (with E070) | yes | `meow_moefuse.cu`, `meow_moefuse.py`, `moe_runner.py` |
| E083 | `VLLM_MEOW_TURN=` any of `tokmemo,inblock,lmcgate,steplog` | yes (all four) | new `meow_turn.py`, new `meow_lmcgate.py`, `tokenizers/hf.py`, `v1/core/sched/scheduler.py`, `v1/core/single_type_kv_cache_manager.py`, `v1/kv_cache_interface.py`, `distributed/kv_transfer/kv_connector/v1/lmcache_mp_connector.py`, `model_runner.py` |
| E084 | `VLLM_MEOW_KV_EVICT_STORED=1` (B3, with LMCache's `LMCACHE_MEOW_EVICT_STORED=1`), `VLLM_MEOW_KV_B4=1` (B4) | yes (both) | new `meow_b4.py`, 15 files under `v1/core/`, `v1/attention/backends/`, `v1/worker/gpu/`, `model_executor/layers/mamba/`, `third_party/flash_linear_attention/ops/`, `models/qwen4_exp/*/ple_layer.py` |
| E091 | with E070; `VLLM_MEOW_MOE_FUSED_STRICT=1` (optional) | no (our production build has the `libcudart.so` link E091 makes unnecessary) | `fused_moe/meow_moefuse.py` |

With every switch unset, each patch except E065a and E065b runs the upstream code path. E065a
changes one call so that it works with the merge base's library; E065b only adds the `dflash`
method and its taps, which run only with a DFlash drafter.

Patch ids: E006a/b/c, E043–E047 and E058 are the Qwen3.8-27B patches of the same ids, ported
(E065 was the port and bring-up of this model; its own two patches are E065a and E065b). E066 and
later are new for this model. Results per experiment, dead ends included:
[results](../../results/README.md).

Native code: E066's `ple_meow_reader.c` is compiled with the system C compiler (`CC`, else `cc`
or `gcc`) on first use into the vLLM cache directory. E070's `meow_moefuse.cu` is compiled with
`nvcc -arch=sm_86` on first use (the `nvidia/cu13` wheel's nvcc first, then CUDA_HOME, then PATH) into
`VLLM_MEOW_MOE_FUSED_CACHE`. Other GPUs need that architecture flag changed and the kernels re-tuned.
Since E091 a failed build runs once per process and logs one ERROR line (before E091 every MoE
layer re-ran nvcc, 41 layers per TP rank); a toolkit without an unversioned `libcudart.so` links
through a link in that cache folder.

## How the series was made and checked (2026-12-05)

- Source: our branch of 111 commits on top of 23ead69 (15 merges). The commits under `vllm/` were
  replayed onto 23ead69 one experiment at a time, in this file's order; each patch is the diff
  between two consecutive states. Our test scripts (outside `vllm/`) are not published.
- One experiment of ours that we do not publish is left out. It touched `envs.py`,
  `models/qwen4_exp/nvidia/model.py`, `v1/engine/input_processor.py`, `v1/worker/gpu/model_runner.py`
  and one new file; it was switched off in every run on the results page.
- Comments and docstrings that named internal files, run labels or work-packet suffixes were
  rewritten (as for vLLM 0.33.0 in the Qwen3.8-27B folder); three log lines now read
  `meow E068 C1:` where our tree printed `meow E065 C1:`. No other line differs.
- Check on a clean checkout of 23ead69: `apply.sh --check` CLEAN (25 of 25), apply OK, then
  `--check` APPLIED. Of the 61 files our tree changes under `vllm/`, all 61 equal our tree with
  the unpublished experiment removed and the comment rewrite applied; `git diff --stat` against
  our tree lists 27 files, all from those two causes (5 files and 22 files).
- `check-upstream.sh qwen4-35b-a3b/vllm/pr71659-23ead69` on 2026-12-05: 25 of 25 OK (18 files
  are created by the series).
- Not checked: a build from source. We ran the tree on the merge base's precompiled wheel only.
- 2026-12-05 evening: E091 added at the end of `series` (made on a clean 23ead69 with the 25
  patches applied; one file). `check-upstream.sh` 26 of 26 OK. Our candidate tree carries the
  same change; `meow_moefuse.py` there differs from the series result in comment lines only.
  On the files of the merged PR commit `937ab38`, 24 of 26 apply with zero fuzz; E083 and E084
  conflict (apply check, not run).

## Cards

### E065a Pass `enable_pdl` to the fused GDN MTP decode op only when it is set
- Switch: none.
- Files: `_custom_ops.py`.
- Problem: the PR head's Python wrapper of `fused_gdn_decode_post_conv_mtp` passes `enable_pdl`;
  the precompiled library of the merge base 40455be has no such argument, so every GDN decode step
  with MTP fails with that library.
- Change: the argument is passed only when it is truthy. PDL is an SM90+ feature; on SM86 it is
  always unset.
- Keep when porting: drop this patch when you build vLLM from the PR head or use a release that
  contains the PR.
- Signs it is off or broken: a TypeError about an unexpected argument count in
  `fused_gdn_decode_post_conv_mtp` at the first decode step.
- Measured: the engine starts and decodes with it (every run on the results page).
- Upstream status: not reported (it is a mismatch between a PR head and an older library).
- Written by: Claude.

### E065b DFlash2 drafter taps for Qwen4-35B-A3B (third party)
- Switch: `--speculative-config '{"method":"dflash",...}'`; `QWEN4_DFLASH_TAP` picks how the
  hyper-connection streams are reduced for the drafter (`mix` default, `streams_mean`, others in
  the patch).
- Files: `model_executor/models/config.py`, `models/qwen4_exp/nvidia/model.py`.
- Problem: the PR allows only `mtp`, `ngram` and `ngram_gpu` drafts for Qwen4Exp, and the model
  exposes no aux hidden states for a DFlash drafter.
- Change: unchanged changed-lines of `patches/qwen4_dflash2_taps.diff` from
  github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090 (commit f096eab); see
  [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES).
- Keep when porting: the tap layers must match the drafter's `target_layers`.
- Signs it is off or broken: `NotImplementedError` "Qwen4Exp speculative decoding supports only its
  native MTP ..." with method `dflash`.
- Measured (2026-12-04, DFlash2 drafter with 7 draft tokens, our E066/E067 on, one run per level):
  aggregate tok/s at 1/2/4/8 requests 281.52 / 363.14 / 648.16 / 828.06 against MTP 2 in the same
  window 257.67 / 417.82 / 663.49 / 1,081.64. Per prompt type see the typev2 table in the results.
  We serve MTP 2; DFlash2 is not used in production.
- Upstream status: third-party patch; DFlash for Qwen4 is not in the PR.
- Written by: Tech2wild (third party), applied unchanged.

### E006a Split-K Triton GEMM for GDN `in_proj_ba` at M ≤ 16
- Switch: `VLLM_E006_SMALL_M=1` (unset = upstream; on the 27B it was on when applied).
- Files: new `model_executor/layers/mamba/gdn/small_m_bf16_gemm.py`, `model_executor/layers/linear.py`,
  `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`.
- Problem: as on the 27B, `in_proj_ba` is a narrow, long-K BF16 GEMM ([32 × 2048] per rank here).
- Change: port of the 27B E006a.
- Keep when porting: see the 27B card. Here upstream already runs `in_proj_ba` on a side stream
  next to `in_proj_qkvz` during graph capture, which hides most of its time.
- Signs it is off or broken: no `small_m_bf16_linear` op in a profile with the switch set.
- Measured (2026-12-04, one RTX 3090, kernel checks): the overlapped pair `in_proj_ba` +
  `in_proj_qkvz` per layer stayed at about 33 µs with or without the port at M 1–16. Not adopted.
- Upstream status: not proposed.
- Written by: Claude (port); the 27B original as on its card.

### E006b Strided q/k/v/a/b views for the Triton GDN spec/decode kernel
- Switch: `VLLM_MEOW_GDN_SPEC_VIEWS=1`; acts only with `VLLM_GDN_DECODE_KERNEL=triton`.
- Files: `qwen_gdn_linear_attn.py`, `third_party/flash_linear_attention/ops/fused_sigmoid_gating.py`.
- Problem: the Triton spec-decode route copies q/k/v/a/b into contiguous buffers.
- Change: port of the 27B E006b.
- Keep when porting: the default SM86 route of this tree is the fused CUDA kernel
  `fused_gdn_decode_post_conv_mtp`, which needs no views.
- Signs it is off or broken: none visible unless the Triton route is selected.
- Measured (2026-12-04, one RTX 3090, kernel checks pass): the default CUDA kernel was the fastest
  in 11 of 12 cells of our verify-step grid, so we keep the default route. Not adopted.
- Upstream status: upstream has part of it.
- Written by: Claude (port).

### E006c Small-M `in_proj_ba` dispatch as a custom op
- Switch: with E006a.
- Files: `small_m_bf16_gemm.py`, `linear.py`, `qwen_gdn_linear_attn.py`.
- Problem and change: as the 27B E006c (the M test must run inside a custom op, not at trace time).
- Measured: kernel checks pass; not adopted (see E006a).
- Written by: Claude (port).

### E043 One-wave split-K with a fused reduce for small-M `in_proj_ba`
- Switch: `VLLM_E006_FAST=1` (with E006a); `VLLM_E006_FAST_SPLIT_K`, `VLLM_MEOW_E006_FAST_BLOCK_K`,
  `VLLM_MEOW_E006_MAX_M` tune it.
- Files: `small_m_bf16_gemm.py`.
- Change: port of the 27B E043.
- Measured (2026-12-04, one RTX 3090): standalone faster than F.linear at M 2–16, but hidden by
  the side-stream overlap in the layer (see E006a). Not adopted.
- Written by: Claude (port).

### E044 DFlash drafter lm_head as an NVFP4 copy
- Switch: `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4`; DFlash2 only. For MTP, upstream already offers the
  same idea as speculative-config `draft_lm_head_quantization: nvfp4`, which we use.
- Files: `v1/worker/gpu/spec_decode/dflash/utils.py`.
- Change: port of the 27B E044.
- Signs it is off or broken: no "Quantized a nvfp4 copy of the lm_head" start-log line.
- Measured (2026-12-04, one RTX 3090, unit check): +137.3 MiB per rank. Not in production (no
  DFlash drafter).
- Written by: Claude (port).

### E045 Vocab-parallel local argmax for the Qwen4 MTP drafter
- Switch: speculative-config `use_local_argmax_reduction: true` (upstream option, which the PR's
  `Qwen4ExpMTP` did not implement).
- Files: `models/qwen4_exp/nvidia/mtp.py`.
- Change: `Qwen4ExpMTP` gets upstream's `LocalArgmaxMixin`, so each TP rank takes the argmax of its
  vocabulary shard and only (value, index) pairs are exchanged.
- Signs it is off or broken: no "Using local argmax reduction for draft token generation" start-log
  line.
- Measured: unit check PASS (one RTX 3090, 2026-12-04); in the step ladder together with E044's
  MTP option, E046, E047 and E058 (results).
- Upstream status: not proposed.
- Written by: Claude.

### E046 Text-only fast path in `prepare_inputs_embeds`
- Switch: `VLLM_FAST_TEXT_EMBEDS=1`.
- Change: port of the 27B E046.
- Measured: unit check PASS, 44 + 7 cases (one RTX 3090, 2026-12-04).
- Written by: Claude (port).

### E047 Short GDN prefill as one in-place recurrent kernel
- Switch: `VLLM_GDN_SHORT_PREFILL_MAX=<tokens>`; we use 256.
- Files: `qwen_gdn_linear_attn.py`, `fused_sigmoid_gating.py`, `model_executor/warmup/qwen_triton_warmup.py`.
- Problem: FlashInfer's GDN prefill needs SM90; on SM86 a prefill is gather + chunk + scatter, which
  costs the same for 1 token as for a few hundred.
- Change: port of the 27B E047; the warm-up compiles the variant with the same strided-view flag
  the layer uses.
- Measured (2026-12-04, one RTX 3090, one sequence, µs per layer with launches): 1 token
  435.8 → 63.1; 8 tokens 473.2 → 89.0; 32 tokens 475.3 → 87.9. Accuracy rows pass (final-state
  error ≤ 3.5e-6 vs ≤ 6.4e-3 for the upstream path, fp32 reference).
- Written by: Claude (port).

### E058 TP ranks use rank 0's drafts and sampler results
- Switch: `VLLM_MEOW_TP_SAMPLE_BCAST=1`.
- Files: new `v1/worker/gpu/meow_tp_bcast.py`, `v1/worker/gpu/model_runner.py`.
- Change: port of the 27B E058 (https://github.com/vllm-project/vllm/issues/70528) to the PR's model
  runner. E080 changes how often the compare runs.
- Signs it is off or broken: no "E058 TP broadcast" line from the TP1 worker.
- Measured: CPU check PASS (2026-12-04); the TP1 start log of the first engine A/B reads `differed=0`.
- Written by: Claude (port).

### E066 Native PLE row reader with async staging
- Switch: `VLLM_MEOW_PLE_ASYNC=1`; `VLLM_MEOW_PLE_THREADS=<n>` (we use 32);
  `VLLM_MEOW_PLE_STATS=<steps>` logs reader statistics; further knobs in `ple_meow.py`.
- Files: new `models/qwen4_exp/nvidia/ple_meow.py`, new `models/qwen4_exp/nvidia/ple_meow_reader.c`,
  `models/qwen4_exp/nvidia/ngram_embedding.py`.
- Problem: the n-gram (PLE) table is 20.48 GB in FP8. With `--engram-config.disk_offload true` the
  PR reads each step's rows from the checkpoint on the host and calls a stream synchronize every
  step, so the GPU queue drains and the next CUDA-graph launch is no longer hidden.
- Change: a C reader (pread with RWF_NOWAIT first, then a thread pool) runs inside a CUDA host
  function on the stream; the CPU does not wait.
- Keep when porting: the table must sit on a disk with fast random 4 KiB reads; see E072 and the
  results for NVMe vs RAM.
- Signs it is off or broken: start-log line `PLE[meow] E065 staging mode=upstream` instead of
  `async`; stats lines with `sync_wait` above 0.
- Measured (2026-12-05, full set otherwise, two runs per arm, aggregate tok/s at 1/2/4/8 requests,
  means): upstream read 263.1 / 441.8 / 695.7 / 1,011.4; E066 268.6 / 432.9 / 707.3 / 1,042.5;
  E066 + E072 overlap 271.9 / 446.8 / 712.0 / 1,079.4.
- Upstream status: not proposed.
- Written by: Claude.

### E067 Skinny-M BF16 GEMM for planned dense layers and lm_head
- Switch: `VLLM_MEOW_DENSE_GEMM=1`.
- Files: new `model_executor/layers/meow_dense_gemm.py`, new `meow_dense_gemm_plans.py`,
  `linear.py`, `vocab_parallel_embedding.py`.
- Problem: only the routed experts are 4-bit in this checkpoint; GDN, QSA, hyper-connection,
  shared-expert projections and lm_head are BF16, and at one request BF16 GEMMs were the largest
  kernel category in our profile.
- Change: a Triton GEMM with plans per (N, K, M) measured on one RTX 3090 for this model's
  per-rank shapes; F.linear for anything unplanned, misaligned, non-BF16 or with bias.
- Keep when porting: re-measure the plans on your GPU and shapes.
- Signs it is off or broken: no "dense GEMM on (VLLM_MEOW_DENSE_GEMM=1): 408 layers planned on
  sm86 in 13 shapes" line on each rank.
- Measured (2026-12-04, MTP 2, one run per level): step at 1 request 9.02 → 8.34 ms; aggregate
  tok/s at 1/2/4/8 236.5 / 378.1 / 629.8 / 987.4 → 257.7 / 417.8 / 663.5 / 1,081.6. Unit check:
  872 (shape, M) points pass.
- Written by: Claude.

### E068 MoE small-M parts C1–C3
- Switch: C1 `VLLM_MEOW_MOE_MARLIN_CFG=<json>` (per-token-count Marlin MoE launch table), C2
  `VLLM_MEOW_MOE_SMALL_M=<M>` (split-K Triton GEMM for router and shared expert), C3
  `VLLM_MEOW_MOE_FUSED_ROUTE=<M>` (softmax top-k and Marlin block alignment in one launch).
- Files: new `fused_moe/meow_moe.py`, `marlin_moe.py`, `fused_topk_router.py`, `linear.py`, `model.py`.
- Measured (2026-12-04, C3 at M ≤ 8 on top of E067, one run per level): 257.7 / 417.8 / 663.5 /
  1,081.6 → 252.9 / 427.3 / 665.6 / 1,036.2 tok/s. Not adopted; E070 replaced this line of work.
- Written by: Claude.

### E069 Determinism tools for the MoE path
- Switch: `VLLM_MEOW_MOE_DET_ALIGN=1` (canonical route order after Marlin MoE alignment);
  `VLLM_MEOW_DET_PROBE=<dir>` (per-prefill forward records on every TP rank; use `--enforce-eager`).
- Files: new `meow_det_probe.py`, `envs.py`, `marlin_moe.py`, `meow_moe.py`, `model.py`.
- Problem: the same request sent alone three times to one server never gave bit-identical prompt
  logprobs. The first differing record was a routed-experts output; upstream
  `moe_align_block_size` places routes with an atomic counter, and the split-K partition per block
  then changes the fp32 summation order.
- Change: DET_ALIGN sorts every expert segment by route index after alignment.
- Measured (2026-12-04, 14 items, 560 prompt positions, three sends per item): without
  DET_ALIGN 0 of 560 positions bit-equal between repeats, KL(top-5) mean 6.13e-2 and 5.59e-2,
  generations identical 0/14 and 1/14; with DET_ALIGN 560/560 and 14/14, KL 0. Cost: 253.8 /
  413.0 / 682.2 / 1,041.7 → 196.3 / 335.1 / 546.6 / 859.1 tok/s at 1/2/4/8. Test tool, not in
  production. See the noise-floor note in the results.
- Written by: Claude.

### E070 Fused small-M routed-expert MoE kernel
- Switch: `VLLM_MEOW_MOE_FUSED=<max M>` (1–32; we use 32); `VLLM_MEOW_MOE_FUSED_CACHE=<dir>` for
  the compiled library; `VLLM_MEOW_MOE_FUSED_KERN`, `_GRID`, `_OCC`, `_K2W` are test knobs.
- Files: new `fused_moe/meow_moefuse.cu`, new `fused_moe/meow_moefuse.py`,
  `fused_moe/runner/moe_runner.py`, `envs.py`, `compressed_tensors_moe_wna16.py`.
- Problem: at decode sizes the upstream MoE runs top-k, alignment and two Marlin GEMMs per layer
  as separate launches on a 256-expert, 8-routed layer.
- Change: one CUDA kernel reads the Marlin INT4 layout directly for M up to the cap; larger M and
  prefill stay upstream. Target layers and the MTP layer are both dispatched (padding mask for the
  target).
- Keep when porting: `-arch=sm_86` and the 82-SM grid are this GPU's.
- Signs it is off or broken: no "MoE fused on (VLLM_MEOW_MOE_FUSED=…)" line, or a "stays upstream"
  line; "MoE fused dispatch: 41 of 41 marked layers dispatched" expected.
- Measured: see E071/E072 (adopted together in one A/B) and the results.
- Correction, 2026-12-05: after a failed nvcc build this patch alone runs nvcc again for every
  MoE layer and logs only a per-layer WARNING (a reader's link failure took about 48 minutes
  before the engine started on the upstream MoE). E091 fixes it.
- Written by: Claude.

### E071 Hyper-connection ops fused into the dense GEMM epilogues
- Switch: `VLLM_MEOW_DENSE_EPI=1` (with E067).
- Files: new `model_executor/layers/meow_dense_epi.py`, `meow_dense_gemm.py`,
  `models/qwen4_exp/nvidia/hyperconnection.py`.
- Change: the HC silu runs in the down GEMM's epilogue and the HC gate-mix in the up GEMM's.
- Signs it is off or broken: no "dense EPI on … HC down+silu fused on 84 layers, HC up+gate-mix
  fused on 84 layers" line.
- Measured (2026-12-04, MTP 2, two interleaved runs each): E066 + E067 base vs base + E070 (cap 16)
  + E071 + E072 overlap: step at 1 request 8.48 / 8.43 → 7.66 / 7.68 ms; aggregate tok/s at
  1/2/4/8, means: 249.5 / 409.3 / 675.8 / 1,073.1 → 275.5 / 453.5 / 732.5 / 1,110.8.
- Written by: Claude.

### E072 PLE read overlap with layer 0, optional RAM row cache
- Switch: `VLLM_MEOW_PLE_OVERLAP=1` (with E066): rows are read and copied on a side stream while
  layer 0 runs. `VLLM_MEOW_PLE_CACHE_MIB=<MiB>`: an mlocked RAM row cache (not adopted).
- Files: `ple_meow.py`, `ple_meow_reader.c`, `ngram_embedding.py`, `host_staged_embedding.py`.
- Signs it is off or broken: start-log `mode=async_overlap overlap_active=True` expected.
- Measured: see E066 for the overlap A/B. RAM cache 512 and 1,024 MiB (2026-12-04, one run each):
  inside the run-to-run spread; with 20–30% of a step's rows new (new n-grams of generated text),
  each step still waits for disk reads.
- Written by: Claude.

### E074 Fused MoE round 2
- Switch: `VLLM_MEOW_MOE_FUSED_V2=1` (with E070); `VLLM_MEOW_MOE_FUSED_KERN=3/4/5` and
  `_CPS`, `_DD`, `_KC` are exploration knobs.
- Files: `meow_moefuse.cu`, `meow_moefuse.py`.
- Change: `mf5_fused` at M ≥ 2 (faster top-k, small-M SM use); M = 1 stays round 1. Bit for bit
  equal to round 1.
- Measured (2026-12-05, two runs per arm): inside the ±5% single-run spread at the engine level
  (cap 16 round 1 vs cap 32 round 2). Adopted with cap 32 because the MoE runs on this path up to
  M = 32 instead of falling back to upstream above 16.
- Written by: Claude.

### E075 L2 warm of the MLP HC down weight during the TP all-reduce
- Switch: `VLLM_MEOW_DENSE_PF=1` (with E067).
- Measured (2026-12-05, two runs per arm): −0.3 / +0.9 / −1.1 / +1.5% at 1/2/4/8, inside the
  spread. Not adopted.
- Written by: Claude.

### E077 Qwen4 thinking and effort mapping, assistant prefill
- Switch: `VLLM_MEOW_QWEN4_THINK=1`, `VLLM_MEOW_QWEN4_EFFORT_MAP=<json>`, `VLLM_MEOW_QWEN4_PREFILL=1`.
- Files: new `meow_qwen4.py`, `parser/qwen4.py`, `renderers/qwen4.py`.
- Problem: our clients send `enable_thinking` and OpenAI-style reasoning effort, and some send a
  final assistant message to continue; the PR's Qwen4 renderer maps neither.
- Change: thinking and effort are resolved per request; a final assistant message is continued
  through `continue_final_message`.
- Signs it is off or broken: no "Qwen4 effort map (E077)" line with an effort map set.
- Measured (2026-12-05, with LMCache): tool and thinking check 35/35, tokenizer and KV check 8/8.
- Written by: Claude.

### E080 Decode-step idle parts
- Switch: `VLLM_MEOW_GFULL=1` (all parts) or a comma list of `skew`, `argmax`, `ple_early`.
- Files: new `meow_gfull.py`, new `model_executor/layers/meow_argmax.py`, new
  `models/qwen4_exp/nvidia/meow_ngram_ctx.py`, `logits_processor.py`, `model_state.py`,
  `meow_tp_bcast.py`, `model_runner.py`.
- Change: `skew` runs E058's compare on a schedule; `argmax` is a Triton row max for the draft
  head's shard argmax; `ple_early` stages PLE rows right after the input ids and builds the n-gram
  context in one launch.
- Signs it is off or broken: the start-log line from `meow_gfull.describe()` lists the parts.
- Measured (2026-12-05, MTP 2, two runs per arm): step at 1 request 7.79 / 7.77 → 7.58 / 7.58 ms;
  aggregate tok/s at 1/2/4/8 270.4 / 461.3 / 726.1 / 1,127.0 and 270.4 / 446.3 / 708.6 / 1,122.3 →
  287.3 / 454.8 / 776.3 / 1,155.1 and 278.8 / 458.9 / 760.6 / 1,137.8.
- Written by: Claude; reviewed by DeepSeek V4.1 Flash (no output-changing defect found).

### E081 Fused MoE round 3
- Switch: `VLLM_MEOW_MOE_FUSED_V3=1` (with E070).
- Files: `meow_moefuse.cu`, `meow_moefuse.py`, `moe_runner.py`.
- Change: router, shared expert, shared gate and the add join the routed experts in one launch
  (`mf6_fused`), dispatched through an opaque op so eligibility is fixed at load.
- Signs it is off or broken: "MoE fused V3 dispatch: 41 of 41 marked layers run the whole block in
  mf6_fused" expected.
- Measured (2026-12-05, E080 on in both, two runs per arm): step at 1 request 7.61 / 7.59 →
  7.47 / 7.48 ms.
- Written by: Claude.

### E083 Agent-turn latency parts
- Switch: `VLLM_MEOW_TURN=` comma list: `tokmemo` (memo of tokenized prompt segments), `inblock`
  (a short turn on a cached history runs in one step), `lmcgate` (skip the LMCache lookup when the
  local hit covers every full chunk), `steplog` (one log line per prompt step, rank 0).
- Files: new `meow_turn.py`, new `meow_lmcgate.py`, `tokenizers/hf.py`, `v1/core/sched/scheduler.py`,
  `v1/core/single_type_kv_cache_manager.py`, `v1/kv_cache_interface.py`,
  `distributed/kv_transfer/kv_connector/v1/lmcache_mp_connector.py`, `model_runner.py`.
- Problem: with LMCache attached, a +50 or +200-token turn on a 128K cached history took
  121–295 ms (server TTFT medians). Per-step logs put the time in prompt steps that run without a
  captured CUDA graph, in tokenization and in the LMCache lookup's queue wait.
- Keep when porting: pair with upstream's `--compilation-config
  prefill_cudagraph_capture_token_sizes` and `--max-num-batched-tokens` (the turn table in the
  results shows each part).
- Signs it is off or broken: "E083 lmcgate: LMCache lookups skipped when the local hit covers every
  full chunk" expected with `lmcgate`.
- Measured: results, "Agent turns".
- Written by: Claude.

### E084 Retained GDN states: evict stored ones first (B3), store the last boundary state (B4)
- Switch: B3 `VLLM_MEOW_KV_EVICT_STORED=1` with LMCache's `LMCACHE_MEOW_EVICT_STORED=1`
  ([LMCache E084](../../lmcache/v0.5.6/README.md)); B4 `VLLM_MEOW_KV_B4=1`.
- Files: new `meow_b4.py` and 15 engine files (see the table).
- Problem: with `--prefix-cache-retention-interval` vLLM keeps GDN state checkpoints per request;
  they fill the pool even when LMCache already holds them. Under `--prefix-match-unit 64` the
  prompt's last full chunk had no state in LMCache, so a restore stopped at the previous checkpoint
  (13,056 of 15,232 tokens in our check).
- Change: B3 evicts retained states that LMCache confirmed as stored first. B4 hands the prompt's
  last block-boundary state to the connector.
- Signs it is off or broken: E084 stats lines (`recorded`, `stored`, `failed`) on the scheduler.
- Measured (2026-12-05, 140K and 180K unique-prefix agents, retention 4352): requests fully
  resident, control 3 / 2 → B3 4 / 3 (no failures). In the merged set the same test read 3 / 2.
  B4's restore length was not re-measured after its fix.
- Written by: Claude; outside review by DeepSeek V4.1 Flash and GLM 5.3 before merge.

### E091 Fused-MoE library: one build attempt per process, a versioned libcudart link
- Switch: active with E070 (`VLLM_MEOW_MOE_FUSED`); `VLLM_MEOW_MOE_FUSED_STRICT=1` (optional) stops
  engine start-up when the library cannot be built or loaded.
- Files: `fused_moe/meow_moefuse.py`.
- Problem: a reader's build failed at the link step (`cannot find -lcudart`: NVIDIA's CUDA 13
  runtime pip wheel, `nvidia-cuda-runtime` under `nvidia/cu13`, ships only `libcudart.so.13`). E070 kept no record of the failure, so each MoE layer ran
  nvcc again, behind the build lock, and logged one WARNING per layer; the engine then served on
  the upstream MoE. Our venv had a hand-made `libcudart.so` link (2026-12-04), so our runs never
  hit it.
- Change: a failed build or load is kept for the process: one ERROR line with the nvcc command and
  its output, the other layers stay upstream with one WARNING and DEBUG lines after it. When the
  toolkit's `lib`, `lib64` or `targets/x86_64-linux/lib` folder holds `libcudart.so.N` and no
  `libcudart.so`, the build adds `-L<cache>/lib` with a `libcudart.so` link to that file. The
  kernel source and the nvcc flags are unchanged, and so is the cache key.
- Signs it is off or broken: "meow E091 MoE fused: library build or load failed" (ERROR) when the
  build fails; otherwise E070's lines.
- Checked (2026-12-05, CPU and one RTX 3090; the kernels were not re-timed):
  - failing nvcc stub, 41 layers: E070 ran nvcc 41 times with 41 WARNING lines; with E091 nvcc ran
    once, with 1 ERROR, 1 WARNING and 40 DEBUG lines; with the strict switch the first layer
    raised.
  - a copy of the pip toolkit without `libcudart.so`: E070's build failed at the link step after
    44.8 s; with E091 it built in 44.5–46.7 s, `readelf` lists `libcudart.so.13` as NEEDED, and
    the library loaded and ran its init on an RTX 3090 (82 SMs).
- Written by: Claude.
