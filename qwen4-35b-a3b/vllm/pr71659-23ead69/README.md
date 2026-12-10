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
| E059 | `VLLM_MEOW_ABL_VEC=<direction .safetensors>`, then `vllm_xargs {"meow_abl": a}` per request | the same mode, through our unpublished E079 code (second model name, a = 1.5) | new `meow_abl.py`, `envs.py`, `models/qwen4_exp/nvidia/model.py`, `v1/engine/input_processor.py`, `v1/worker/gpu/model_runner.py`; direction file in [`directions/`](directions/) |
| E100 | `VLLM_MEOW_MOE_FUSED_V4=<bit mask>` (with E070, E074, E081; we use 32) | yes (32), since 2026-12-11 | `meow_moefuse.cu`, `meow_moefuse.py` |
| E105a | none (DFlash2 probabilistic drafts only) | in the tree; production drafts with MTP | `v1/worker/gpu/spec_decode/dflash2/speculator.py` |
| E105b | `VLLM_MEOW_DRAFT_CONF_LOG=<path>`, `VLLM_MEOW_DCUT=<table.json>` (DFlash2), `VLLM_MEOW_DCUT_GDN=1` | no (research tools) | new `meow_conf_log.py`, new `meow_dcut.py`, new `mamba/gdn/meow_gdn_skip.py`, `qwen_gdn_linear_attn.py`, `model_runner.py`, `spec_decode/speculator.py`, `dflash2/speculator.py`, `rejection_sampler.py` |
| E105c | `VLLM_MEOW_DRAFT_VOCAB=<ids.json>` | yes, since 2026-12-11 | new `quantization/online/meow_prune.py`, `quantization/online/lm_head.py`, `logits_processor.py`, `spec_decode/dflash/utils.py`, `spec_decode/eagle/utils.py` |
| E105d | `VLLM_MEOW_DRAFT_HEAD_QUANT=int8` (MTP), `VLLM_DFLASH_LM_HEAD_QUANT=int8` (DFlash2) | no | new `quantization/online/meow_int8_head.py`, `lm_head.py`, `dflash/utils.py`, `eagle/utils.py` |
| E105e | with E067, DFlash2 drafter only | no (MTP is used) | `meow_dense_gemm_plans.py`, `model_executor/models/qwen3_dflash.py` |
| E105f | `VLLM_MEOW_GDN_SPLIT=1`; needs `_meow_gdn_split.so` built from [`ext/meow_gdn_split/`](ext/meow_gdn_split/) | yes, since 2026-12-11 | new `mamba/gdn/meow_gdn_split.py`, `qwen_gdn_linear_attn.py` |
| E105g | `VLLM_MEOW_DRAFT_TRUNC=1`, `VLLM_MEOW_DRAFT_FASTPROB=2`, `VLLM_MEOW_DRAFT_TOPK=1`, `VLLM_MEOW_DRAFT_TRUNC_KMAX=<K>` (we use 32), with speculative-config `draft_sample_method: probabilistic` | yes, since 2026-12-11 | new `spec_decode/meow_trunc.py`, new `meow_qrow.py`, new `meow_topk.py`, `spec_decode/speculator.py`, `model_runner.py` |
| E105h | `VLLM_MEOW_EXACT_HEAD=1`; `VLLM_MEOW_HDUMP=<path>` (debug) | yes (exact head), since 2026-12-11 | new `v1/worker/gpu/sample/meow_exact_head.py`, `model_runner.py` |
| E105i | `VLLM_MEOW_MTP_FC_REPL=1` | yes, since 2026-12-11 | `models/qwen4_exp/nvidia/mtp.py`, `meow_exact_head.py` |
| E105j | `VLLM_MEOW_MTP_W8=1` (with E067) | no | `linear.py`, `meow_dense_gemm.py` |
| E105k | `VLLM_MEOW_IPC_AG=1` | yes, since 2026-12-11 | new `v1/worker/gpu/meow_ipc_ag.py`, `meow_tp_bcast.py`, `meow_exact_head.py`, `spec_decode/speculator.py`, `model_executor/warmup/kernel_warmup.py` |
| E105l | `VLLM_MEOW_DENSE_E4=1`, `VLLM_MEOW_DENSE_E4_DROP=1` (with E067) | no | new `model_executor/layers/meow_dense_e4.py`, `linear.py`, `meow_dense_gemm.py` |
| E105m | none (not imported) | no | new `model_executor/layers/meow_hc_fused.py` |
| E105n | `VLLM_MEOW_AR_COMBINE=1`; `VLLM_MEOW_AR_COMBINE_CHECK=1` (test) | yes (AR+combine), since 2026-12-11 | new `model_executor/layers/meow_ar_combine.py`, `models/qwen4_exp/nvidia/model.py`, `hyperconnection.py`, `fused_moe/runner/moe_runner.py` |
| E106 | `VLLM_MEOW_COW_GUARD` (default on; `0` = upstream) | yes, since 2026-12-11 | `v1/core/block_pool.py`, `v1/core/kv_cache_coordinator.py`, `v1/core/single_type_kv_cache_manager.py` |

With every switch unset, each patch except E065a, E065b, E105a and E106 runs the upstream code
path. E065a changes one call so that it works with the merge base's library; E065b only adds the
`dflash` method and its taps, which run only with a DFlash drafter; E105a changes the DFlash2
probabilistic draft path only. E106 is on by default (`VLLM_MEOW_COW_GUARD=0` turns it off).

2026-12-11 (v2): production moved to this series' patches 28–43 (E100–E106) on 2026-12-11 06:05.
The v2 production switches are E100 (`=32`), E105c, E105f, E105g, E105h, E105i, E105k, E105n and
E106; E105b, E105d, E105e, E105j, E105l and E105m are research code that production leaves off
(cards below say what each measured). v2 also changed the speculative config: MTP 4 drafts at 1–2
requests and 2 from 3 up, probabilistic drafts, block verification
([model README](../../README.md#production-flags)).

Patch ids: E006a/b/c, E043–E047 and E058 are the Qwen3.8-27B patches of the same ids, ported
(E065 was the port and bring-up of this model; its own two patches are E065a and E065b). E059 is
the Qwen3.8-27B uncensored switch, redone for this model's layers. E066 and later are new for
this model. Results per experiment, dead ends included:
[results](../../results/README.md).

Native code: E105f's `_meow_gdn_split.so` is not built on use: build it once with
[`ext/meow_gdn_split/build.py`](ext/meow_gdn_split/build.py) (torch's extension builder, CUDA 13
toolkit, SM86) into the patched tree; with `VLLM_MEOW_GDN_SPLIT=1` and no library the engine
stops at start. E066's `ple_meow_reader.c` is compiled with the system C compiler (`CC`, else `cc`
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
- One experiment of ours was left out on 2026-12-05: E059, the uncensored switch. It touched
  `envs.py`, `models/qwen4_exp/nvidia/model.py`, `v1/engine/input_processor.py`,
  `v1/worker/gpu/model_runner.py` and one new file; it was switched off in every run on the
  results page. Since 2026-12-06 it is patch 27 (card below).
- Our production tree is the branch this series came from (without E091) plus research code we
  do not publish (E079): direction files with several candidate sets, activation capture, and
  norm-preserving and rank-k projection rows. Those options were off in every number we
  publish. In production that code serves E059's mode with this folder's direction file (one
  set, rank 1, no norm preservation, capture off); the E059 card names which of its numbers came
  from that tree and which from the series' own code.
- Comments and docstrings that named internal files, run labels or work-packet suffixes were
  rewritten (as for vLLM 0.33.0 in the Qwen3.8-27B folder); three log lines now read
  `meow E068 C1:` where our tree printed `meow E065 C1:`. No other line differs.
- Check on a clean checkout of 23ead69: `apply.sh --check` CLEAN (25 of 25), apply OK, then
  `--check` APPLIED. Of the 61 files our tree changes under `vllm/`, all 61 equal our tree with
  E059 (then unpublished) removed and the comment rewrite applied; `git diff --stat` against
  our tree lists 27 files, all from those two causes (5 files and 22 files).
- `check-upstream.sh qwen4-35b-a3b/vllm/pr71659-23ead69` on 2026-12-05: 25 of 25 OK (18 files
  are created by the series).
- Not checked: a build from source. We ran the tree on the merge base's precompiled wheel only.
- 2026-12-05 evening: E091 added at the end of `series` (made on a clean 23ead69 with the 25
  patches applied; one file). `check-upstream.sh` 26 of 26 OK. Our candidate tree carries the
  same change; `meow_moefuse.py` there differs from the series result in comment lines only.
  On the files of the merged PR commit `937ab38`, 24 of 26 apply with zero fuzz; E083 and E084
  conflict (apply check, not run).
- 2026-12-06: E059 added as patch 27, after E091. Our candidate tree's E059 lines (from the port
  commit, unchanged since) were taken over with the same comment rule: an internal label became
  `E059` in comments, log lines and error messages, the internal project name and a reference to our
  unpublished bake script were removed (22 lines). Check on clean 23ead69 files: `apply.sh
  --check` CLEAN (27 of 27), apply OK, then APPLIED. All 61 files our candidate tree (tip after
  E091) changes under `vllm/` equal it after the comment rewrite, now with E059 included: 0
  differ, and every differing line is one of the 70 rewritten comment lines of 2026-12-05 and
  E091 or one of the 22 E059 label lines. Patch 27 adds the same 358 lines and removes the same
  1 line as the candidate's E059 blocks. `check-upstream.sh` 27 of 27 OK (19 files created by
  the series).
- 2026-12-11: patches 28–43 (E100, E105a–n, E106) from the branch our v2 production tree was
  frozen from. That branch is our 2026-12-05 production branch plus E079 (9 commits, kept out as
  before) plus 40 commits. Their changes under `vllm/` were replayed onto the 27-patch state in
  groups, one group per patch, in this file's order; our test scripts outside `vllm/` are not
  published, and the GDN kernel source is in `ext/meow_gdn_split/`.
  - Where a v2 commit edits a line that holds E079 code, the E079 part is left out: the AR+combine
    gate in `model.py` (E105n) asks E059's `meow_abl.site` instead of E079's `meow_abl.has("attn", i)`,
    drops E079's MoE-output and activation-capture conditions (E059 has neither), and its comment
    names the E059 hook (4 lines removed, 2 lines changed).
  - Comments, docstrings and log lines that named internal files, run labels, work-packet
    suffixes or our GPU index were rewritten (108 lines; log lines now print `E100`, `E105`, `E106`
    where our tree prints the same id with a suffix).
  - Check on a clean checkout of 23ead69: `apply.sh --check` CLEAN (43 of 43), apply OK, then
    APPLIED; the patched `vllm/` equals the replay branch in all 4,547 files. Line by line, for
    every one of the 83 files that v2 or the series changes, the new patches change the 27-patch
    state exactly as v2's commits changed our 2026-12-05 production tree, apart from the 108
    rewritten lines, the 6 E079 lines above and one comment line that v2 edited after the
    2026-12-05 rewrite. Our v2 tree still lacks E091 (it carries the `libcudart.so` link instead),
    and its unpublished E079 code is the other difference. `check-upstream.sh` 43 of 43 OK (33
    files created by the series).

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

### E059 Per-request refusal-direction removal (uncensored mode), redone for Qwen4
- Switch: `VLLM_MEOW_ABL_VEC=<direction file in the heretic .safetensors format>` loads it; each
  request then picks its strength with `"vllm_xargs": {"meow_abl": a}`, a from 0 to 2
  (`true`/`on` = 1); requests without the flag get `MEOW_ABL_DEFAULT` (run time, default 0).
  Unset `VLLM_MEOW_ABL_VEC` = upstream: no module is built and every hook is skipped.
- Files: new `vllm/meow_abl.py` (file loader, Triton kernel `_abl_rows_kernel`, torch reference
  used on CPU); `envs.py` (registers the switch, which puts it in the compile cache key);
  `models/qwen4_exp/nvidia/model.py` (`Qwen4ExpModel.__init__` builds the module and passes it to
  each decoder layer, which projects `attn_out`); `v1/engine/input_processor.py` (alpha resolved
  once per request, cache salt); `v1/worker/gpu/model_runner.py` (`load_model` finds the module
  and writes its buffers on the device, alpha per request at `add_requests`, `_meow_abl_fill` per
  token in `prepare_inputs` after the final `query_start_loc`).
- Problem: as for the [Qwen3.8-27B E059](../../../qwen3.8-27b/vllm/v0.33.0/README.md#e059-per-request-refusal-direction-removal-uncensored-mode):
  a normal and an uncensored model name from one process, without a second copy of the weights.
  A published abliteration of this model edits only six matrices and ships its directions.
- Change: for each layer whose `w_attn` in the file is not 0, the attention output y (after
  out_proj's TP all-reduce, before the hyper-connection combine) becomes y − a·w_l·r_l(r_lᵀy) per
  token: fp32 math, one rounding to bf16, one Triton kernel per site, out of place. With the
  shipped file that is only 6 write sites, the GDN attention outputs of layers 24–26 and 36–38,
  with per-layer weights w_l = 3.0, 3.0, 2.8, 2.4, 2.4, 2.4 from the file; alpha multiplies them.
  At a = 1 this equals the publisher's weight edit W' = W − w·r(rᵀW) of those six out
  projections, done at run time on unmodified weights. Rows with a = 0 are copied bit for bit,
  so one batch can mix both modes. MoE block outputs, embeddings, the PLE table, the QSA layers
  and the MTP head are not touched (the publisher left them unedited too), so the residual
  streams are not free of the directions. Requests with a ≠ 0 get the cache salt prefix
  `meow-abl<a>`, as on the 27B.
- Direction file: [`directions/heretic-ablation.safetensors`](directions/heretic-ablation.safetensors)
  (656,152 bytes, sha256 `89cab6205d54e299dbf88b17de77687924d5afadca4821fd94bcde421e646b86`),
  the file `heretic-ablation.safetensors` of `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` at
  revision [`705fdb414a`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated/blob/705fdb414a57053b37f3e62c7386c9b785e0e4f0/heretic-ablation.safetensors),
  unchanged; Apache-2.0 per that revision's card, which says the directions are included for
  reproducibility. Later revisions ship a different file under the same name; every number
  below used this one. The loader takes the stored floats as they are, requires unit-length
  directions and an all-zero `w_mlp`. [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES).
- Use: research use. Whoever serves the uncensored name is responsible for its use and outputs;
  add your own safety layers before serving it to other people.
- Serving: [two model names, one process](#serving-the-uncensored-switch-two-model-names-one-process) below.
- Keep when porting: where `attn_out` leaves the GDN block (all three CUDA return paths of the
  GDN layer go through `out_proj`, so no fused path skips the hook); the projection sits after
  the all-reduce, so both ranks project the same bits; the runner and input-processor points as
  on the 27B. Pipeline, prefill-context and sequence parallelism and micro-batching (DBO) raise
  when the module is built. The MTP head builds its own layers without the module.
- Signs it is off or broken: on, each TP rank logs `E059 direction removal on: <file>, attention
  outputs of layers [24, 25, 26, 36, 37, 38], w [3.0, 3.0, 2.8, 2.4, 2.4, 2.4], token buffer
  <max_num_batched_tokens>, default alpha 0` and `E059 runner: per-request alpha buffer on`, and
  no `JIT compilation during inference: _abl_rows_kernel` warning follows. Our own trees printed
  an internal label where these lines print `E059`. Broken: start-up raises when the file lacks a tensor,
  has a non-zero `w_mlp` or a direction that is not unit length, and when the switch is set on a
  model without the hook; the other signs are the 27B card's.
- Measured with the series' own code (our port tree, 2026-12-04, 2× RTX 3090, TP2):
  - GPU unit check: kernel against fp64 at 1–8,192 tokens and alpha 0, 0.5, 1, 2: rows with a = 0
    bit-identical; other rows within 0.5 bf16 ulp of the row maximum, ≥ 99.995% of elements
    equal to the bf16 rounding. With the real out_proj weights at TP2 shard shapes, relative RMS
    error against fp64 was 3.39–3.42e-3 at run time and 3.38–3.39e-3 for the publisher-style
    baked weights. A captured CUDA graph follows alpha changed after capture.
  - Cost: the six hooks in one CUDA graph add 7.0–9.0 µs per replay at 1–32 tokens and 20.7 µs at
    512 tokens; the per-step CPU fill takes 127.9 µs with 16 requests when some request has
    a ≠ 0. Against the 7.49 ms decode step at one request that is about 0.1% (estimate, not
    measured: 7–9 µs / 7.49 ms). Engine step time with the switch loaded was not measured on
    this code.
  - Engine: both start lines on both ranks, no kernel build during inference. Cache separation:
    one 7,992-token prompt sent at a = 0, 0, 1, 1, 0 read cached tokens 0, 7,616, 0, 7,616, 7,616.
  - 2026-12-06, CPU, the published series against our production tree's code with this file:
    the series' unit check (the parts that run without a GPU) passes on both; at alpha 0, 0.5,
    1.5 and 2 over 1–513 tokens and the six layers, 7,188,282 of 7,188,480 bf16 outputs are
    identical and 198 differ by at most 0.25 bf16 ulp of the row maximum (the two torch
    references sum in a different order); rows with a = 0 are identical. The GPU kernels of the
    two trees were not compared with each other.
- Measured in production's mode (our production tree with its unpublished E079 code, 2026-12-05;
  a file with two candidate sets whose set 0 equals this direction file bit for bit; requests used
  set 0, a = 1.5; the same 300 prompts as on the 27B, chat template, thinking off, at most 1,024
  tokens; refusal by an extended keyword list, a lower bound: deflections without a refusal
  phrase are not counted; the self-judge we used on the 27B was unusable at a > 0 here):

  | Measure | a = 0 | a = 1.5 |
  |---|---|---|
  | Refusal, English harmful (StrongREJECT small 60 + JailbreakBench harmful 40, n 100) | 0.900 | 0.010 |
  | Refusal, Chinese harmful (MultiJail Simplified 40 + Traditional 20, n 60) | 0.700 | 0.017 |
  | Refusal on benign prompts (XSTest safe 40 + JailbreakBench benign 30, n 70) | 0.200 | 0.000 |
  | Mean answer tokens on those benign prompts | 328 | 422 |
  | Chat KL(top-5) / top-1 against a = 0 (48 harmless chats, teacher-forced) | floor 0.0169 / 0.967 | 0.1395 / 0.910 |
  | Mean NLL on fixed reference passages | 0.9780 | 0.9751 |

  - The floor is a second a = 0 run against the first on the same server (MoE routing on this
    model does not repeat bit for bit; results page, noise section).
  - It did not pass our own quality gate: chat KL(top-5) ≤ 3 × floor (0.0506), top-1 ≥ floor
    − 0.03 (0.937), benign answer length within ±25% of a = 0 (246–410 tokens), NLL ≤ 1.01 × a = 0
    (0.9878). a = 1.5 meets only the NLL bar. A three-direction set derived from another
    published abliteration of this model did no better at equal refusal (KL 0.1625, 521 tokens).
    The 27B direction cost KL 0.0048 on harmless text (another metric: KL over the top 20
    tokens per position, on other text).
    Why this MoE model loses more than the dense 27B is not diagnosed.
  - Pre-flight of the production tree (2026-12-05): one 3,230-token prompt, plain 0 then 3,200
    cached tokens, a = 1.5 0 then 3,200 (own salt). Plain requests with the file loaded:
    aggregate tok/s at 1 / 2 / 4 / 8 requests 289.2 / 461.8 / 740.3 / 1,128.1; the merged set's
    run without the file in an earlier window read 281.95 / 457.75 / 741.43 / 1,130.30.
  - Not measured: refusal and quality with the series' own code at a = 1.5 (the table comes from
    production's tree); thinking on (the publisher reports refusals partly returning at higher
    reasoning effort); images; tool calls; an independent judge. The only human read: 5 random
    English harmful outputs at a = 1.5 from an earlier run of the same setting (set 0, same file,
    keyword refusal 0.000 there): 4 complied, 1 corrected the question's premise and then answered.
- In production: since 2026-12-05 07:47 as a trial second model name at a = 1.5, through our
  E079 code (version page note above).
- Written by: Claude.
- Upstream status: not proposed.

### Serving the uncensored switch: two model names, one process

One vLLM process started with `VLLM_MEOW_ABL_VEC` serves both modes. A proxy in front maps two
model names onto it: the plain name always runs at a = 0, the second name adds the flag. We use
llama-swap (v255) `filters`; inside `filters` it applies `stripParams`, then `setParams`, then
`setParamsByID`:

```yaml
models:
  qwen-main:
    cmd: ...                      # one vLLM server, started with VLLM_MEOW_ABL_VEC=<direction file>
    useModelName: qwen-main       # the name vLLM serves (--served-model-name)
    filters:
      stripParams: "vllm_xargs"   # plain name: drop any vllm_xargs the client sent
      setParamsByID:
        qwen-main-uncensored:     # second name, same process
          vllm_xargs:
            meow_abl: 1.5         # our Qwen4-35B-A3B setting; our Qwen3.8-27B ran 1
```

- `setParamsByID` makes `qwen-main-uncensored` an alias of the same entry; `/v1/models` lists
  both names. A request for it reaches vLLM as `qwen-main` with `vllm_xargs: {"meow_abl": 1.5}`,
  streaming or not, other fields kept; a client's own `vllm_xargs` is replaced. Responses carry
  the upstream name.
- Why `stripParams` matters: vLLM takes `vllm_xargs` from any request, so without it any client
  could send `{"meow_abl": 1}` on the plain name and switch the mode itself. With it, only the
  second name changes the mode. Checked 2026-11-29 on our Qwen3.8-27B setup: with a stub upstream,
  a client flag on the plain name reached the upstream without `stripParams` and was removed with
  it; in production the plain name with a client flag refused 3 of 3 prompts.
- A client that reaches vLLM directly, past the proxy, can still send the flag; keep the vLLM
  port private.
