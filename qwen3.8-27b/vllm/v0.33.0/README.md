# vLLM 0.33.0

Upstream: `vllm-project/vllm` tag `v0.33.0`. Apply order: [`series`](series).
In our production since 2026-11-04 (E031 since 2026-11-13; patch set v2 = E042–E047, E052 and E053 since 2026-11-28; E058 and E059 since 2026-11-29) together with [LMCache 0.5.6 + E014](../../lmcache/v0.5.6/README.md).
Rig and flags: [model README](../../README.md#test-rig).
Scope: written for Qwen3.8-27B (48 GDN + 16 attention layers) with the DFlash2 drafter on
2× RTX 3090 only; no attempt at generality. See [Scope](../../README.md#scope-one-model-one-rig).

| Patch | Switch | Files |
|---|---|---|
| E003 | `VLLM_TRITON_FP8_SW_DEQUANT=1` | `v1/attention/backends/triton_attn.py`, `v1/attention/ops/triton_unified_attention.py` |
| E005 | `VLLM_KV_GROUP_SIZE=<int>` | `v1/core/kv_cache_planning.py` |
| E006a | on when applied (`VLLM_E006_SMALL_M=0` off, with E006c) | new `model_executor/layers/mamba/gdn/small_m_bf16_gemm.py`, `model_executor/layers/linear.py`, `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` |
| E006b | on when applied | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, `third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` |
| E006c | `VLLM_E006_SMALL_M=0` turns E006a/c off | `model_executor/layers/mamba/gdn/small_m_bf16_gemm.py`, `linear.py`, `qwen_gdn_linear_attn.py` |
| E031 | `VLLM_E031_SWA_FINE_HITS=1` plus `--prefix-match-unit 64` | `v1/core/single_type_kv_cache_manager.py`, `v1/worker/utils.py`, `v1/worker/mamba_utils.py` (debug log) |
| E042 | `VLLM_TRITON_SWA_3D=1` | `v1/attention/ops/triton_unified_attention.py`, `v1/attention/ops/triton_attention_helpers.py` |
| E043 | `VLLM_E006_FAST=1` (optional `VLLM_E006_FAST_SPLIT_K=<int>`, default 80) | `model_executor/layers/mamba/gdn/small_m_bf16_gemm.py` |
| E044 | `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4` | `config/speculative.py`, `v1/worker/gpu/spec_decode/dflash/utils.py`, `v1/spec_decode/llm_base_proposer.py` |
| E045 | `VLLM_DFLASH_LOCAL_ARGMAX=1` | `model_executor/models/qwen3_dflash.py`, `v1/worker/gpu/spec_decode/speculator.py`, `v1/spec_decode/llm_base_proposer.py` |
| E046 | `VLLM_FAST_TEXT_EMBEDS=1` | `v1/worker/gpu/model_states/default.py`, `v1/worker/gpu/mm/encoder_runner.py` |
| E047 | `VLLM_GDN_SHORT_PREFILL_MAX=<tokens>` (we use 256) | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`, `third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` |
| E052 | `VLLM_E052_PLAN_NO_WAIT=1` | `v1/attention/backends/flashinfer.py`, new `v1/attention/backends/meow_e052.py`, new `v1/worker/gpu/meow_step_timing.py`, `v1/worker/gpu/model_runner.py` |
| E053 | `VLLM_MEOW_MARLIN_WC=1` plus `VLLM_MEOW_MARLIN_LIB=<path to meow_wc.so>` | `model_executor/layers/quantization/utils/marlin_utils.py`; extension sources in [`ext/meow_wc/`](ext/meow_wc/) |
| E058 | `VLLM_MEOW_TP_SAMPLE_BCAST=1` | new `v1/worker/gpu/meow_tp_bcast.py`, `v1/worker/gpu/model_runner.py` |
| E059 | `VLLM_MEOW_ABL_VEC=<direction .npy>`, then `vllm_xargs {"meow_abl": a}` per request | new `meow_abl.py`, `envs.py`, `model_executor/models/qwen3_next.py`, `model_executor/models/qwen3_5.py`, `v1/worker/gpu/model_runner.py`, `v1/engine/input_processor.py`; direction file and its script in [`directions/`](directions/) |

Paths are under `vllm/`.

Single-request decode step time, greedy, 300 tokens, LMCache off (2026-11-03/04):

| Setup | ms per step | KV pool tokens |
|---|---|---|
| 0.33.0 unpatched | 27.10–27.47 | 394,971 |
| + E003 | 21.77–22.10 | 396,364 |
| + E003 + E005 | 21.0–21.3 | 488,000 |
| + E003 + E005 + E006a/b/c with `VLLM_E006_SMALL_M=0` | 21.15–21.4 | 488,000 |
| + E003 + E005 + E006a/b/c | 19.74–19.91 | 488,000 |
| 0.33.0 without speculative decoding, for reference | 14.23–14.31 | 633,831 |

Each speculative step verifies up to 7 drafted tokens, so tokens per second depends on the
acceptance rate. Tokens per second by prompt type, before and after:
[vllm-hybrid-mamba-notes](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes).
Every experiment behind these rows: [results](../../results/README.md).

Correction 2026-11-07: the unpatched and + E003 rows first read 27.1–27.9 and 21.8–22.3 ms;
those ranges also held production-sampling runs. The greedy runs are above (run record E004).

Patch set v2 against the same wheel without patches, measured 2026-11-28 on the current
hardware (Ryzen 9 5900X, GPUs at a 300 W limit; the table above was measured with a
Ryzen 5 5600 at 250 W). Same method, rows cumulative:

| Setup | ms per step | KV pool tokens |
|---|---|---|
| 0.33.0 unpatched, upstream defaults | 25.11–26.03 | 393,229 |
| + patch set v1 (E003, E005, E006a/b/c, E031, PCIe IPC all-reduce) | 18.25–18.29 | 486,666 |
| + E042–E047 and upstream `VLLM_GDN_DECODE_KERNEL=triton` | 16.78–16.89 | not read |
| + E052, E053 = patch set v2 | 15.81–15.84 | 466,666 |

The third row comes from an earlier window of the same day (3 runs; v1 read 18.33–18.36 and
v2 15.80–15.82 ms there). The other three 2026-11-28 ranges are the minimum and maximum of
`step_ms_wall` over 6 readings (code, prose, mixed × 2) in one arm: unpatched 25.11–26.03,
v1 before the v2 arm 18.25–18.29, v2 15.81–15.84. The repeat v1 arm after v2 reached 18.31 ms
on one of 6 readings. The median of the same six unpatched readings is 25.42 ms.
The 25.1 ms mark on the 2026-11-28 chart is the fastest of those six, printed to 0.1 ms.
Output of v2 against v1: top-20 decode logit KL 4.71e-4, top-1 agreement 99.56% over 1,125
greedy tokens; not bitwise identical.

Switches of patch set v2, added to v1's:

```
VLLM_TRITON_SWA_3D=1 VLLM_E006_FAST=1 VLLM_DFLASH_LM_HEAD_QUANT=nvfp4 VLLM_GDN_DECODE_KERNEL=triton
VLLM_DFLASH_LOCAL_ARGMAX=1 VLLM_FAST_TEXT_EMBEDS=1 VLLM_GDN_SHORT_PREFILL_MAX=256
VLLM_E052_PLAN_NO_WAIT=1 VLLM_MEOW_MARLIN_WC=1 VLLM_MEOW_MARLIN_LIB=<path>/meow_wc.so
```

`VLLM_GDN_DECODE_KERNEL` is upstream's own switch (note at the end of this page). E053 needs a
library built from [`ext/meow_wc/`](ext/meow_wc/) (see its card); without it the patch stays off.
Since 2026-11-29 production also sets `VLLM_MEOW_TP_SAMPLE_BCAST=1` (E058), against a TP rank
desync of the DFlash2 drafter; see its card. From 2026-11-29 21:20 it also set
`VLLM_MEOW_ABL_VEC` (E059, the uncensored switch) and served a second model name for it; see
its card.

---

### E003 Triton fp8 e4m3 KV on pre-SM89 GPUs

- Switch: `VLLM_TRITON_FP8_SW_DEQUANT=1`. Off by default; when off, or on SM89 and newer,
  or on non-CUDA platforms, the code path is upstream's.
- Files: `vllm/v1/attention/backends/triton_attn.py` (module flag `_SW_FP8_KV`, the fp8
  check in `__init__`, `supports_quant_query_input`, the KV view in `forward`,
  `do_kv_cache_update`); `vllm/v1/attention/ops/triton_unified_attention.py`
  (`_decode_e4m3fn`, `_cast_kv_tile`).
- Problem: the Triton attention backend refuses fp8 KV below SM89 (`native FP8 (fp8e4nv)
  requires SM89+`); Triton cannot compile fp8e4nv loads and stores on sm86 (we got a
  `CompilationError` for both with Triton 3.7.1). FlashInfer serves fp8 KV on sm86, but
  its metadata build for the DFlash drafter calls `seq_lens.to("cpu")` every step
  (`v1/attention/backends/flashinfer.py:1670-1679` in 0.33.0), a host sync that runs eager.
- Change: KV writes go through the CUDA op `reshape_and_cache_flash`, the same op the
  FlashInfer backend uses on sm86, with the cache viewed as uint8. Reads pass the cache to
  Triton as uint8; `_cast_kv_tile` decodes e4m3fn bytes with bit operations into fp16,
  multiplies by 2^8 to fix the exponent bias, then applies the tensor scale. The query
  stays bf16. The target keeps FlashInfer + fp8; the drafter moves to Triton + fp8.
- Keep when porting: bytes 0x7F and 0xFF decode to NaN (not ±480). Only `fp8` and
  `fp8_e4m3` are accepted (the bit trick is wrong for e5m2). Writes always use the CUDA op;
  the Triton write kernel is not touched. Query quantization is off while the switch is on
  (`tl.static_assert` rejects an fp8 query). `_SW_FP8_KV` is true only below SM89.
- Signs it is off or broken: `FP8 KV cache is not supported by the Triton attention
  backend` at start (switch unset); `type fp8e4nv not supported in this architecture` (some
  Triton kernel received an fp8 tensor, e.g. a quantized query). The log line
  `Triton attention: fp8 e4m3 KV via software dequant (E003)` confirms it is on.
- Measured: kernel test on 2026-11-03: written bytes equal torch's fp8 cast bit for bit;
  attention output vs a bf16 reference differs by at most 2.4e-4 (causal) and 7.8e-3
  (non-causal), from tile size 32 vs 16 accumulation order; all 256 encodings decode equal
  to independent arithmetic. GPU A/B on 0.33.0, greedy: decode step 27.10–27.47 → 21.77–22.10 ms,
  greedy outputs 6/6 identical.
- Written by: Claude (0.28.0 version), hardened by Codex; ported to 0.33.0 by Codex.
- Upstream status (2026-11-07): we found no upstream PR doing this.

### E005 Hybrid KV cache group size override

- Switch: `VLLM_KV_GROUP_SIZE=<positive int>` (we use 16). Unset = upstream.
- Files: `vllm/v1/core/kv_cache_planning.py` (the default uniform-page grouping function).
- Problem: the hybrid KV cache manager sizes groups by the smallest layer count among the
  attention types. With the 5-layer DFlash2 drafter that is 5: the 16 target attention
  layers become 4 groups × 5 slots with 4 empty slots, and the 48 GDN layers 10 groups.
  0.33.0 logs `Add 4 padding layers, may waste at most 25.00%`.
- Change: the switch sets the group size. With 16: attention 1 group × 16, GDN 3 groups,
  and the drafter's group padded from 5 to 16 slots.
- Keep when porting: only a bucket made entirely of drafter (`is_draft`) sliding-window
  layers may be padded with empty slots. Every target bucket must divide exactly, or start
  fails with a ValueError; there is no silent fallback. A new group size changes the KV
  layout, so an external KV store (LMCache L2) needs a fresh directory, and the connector
  must handle several KV groups (the built-in `lmcache_mp_connector.py:70`
  `reformat_block_ids` in 0.33.0 does not).
- Signs it is off or broken: no `E005: VLLM_KV_GROUP_SIZE overrides 5 -> 16` line at start
  (other grouping paths return before this code); `VLLM_KV_GROUP_SIZE must be a positive
  integer`; a divisibility ValueError. Setting 5 also fails (48 and 16 are not multiples of
  5), so an A/B baseline leaves the variable unset.
- Measured (2026-11-03, E003 on in both): KV pool 396,364 → 488,000 tokens (+23.1%),
  decode step 21.77–22.10 → 21.03–21.30 ms, greedy outputs 6/6 identical.
- Written by: Codex.
- Upstream status (2026-11-07): the vLLM hybrid KV cache manager design doc says the
  grouping heuristic will be revisited when a model gives a bad result; we found no
  override upstream.

### E006a Small-M split-K Triton GEMM for GDN `in_proj_ba`

- Switch: on when applied; `VLLM_E006_SMALL_M=0` turns it off (read inside the E006c op).
- Files: `vllm/model_executor/layers/linear.py` (`UnquantizedLinearMethod.apply` calls the
  Triton path for layers tagged `small_m_bf16_gemm`), `qwen_gdn_linear_attn.py` (tags
  `in_proj_ba`), new `vllm/model_executor/layers/mamba/gdn/small_m_bf16_gemm.py` (the kernel).
- Problem: during spec decode `in_proj_ba` runs at M=8, N=48, K=5120 and lands on a cutlass
  16×16 WMMA bf16 kernel: 34.7 µs per call in isolation, 38.1 µs per call and 1,818 µs per
  decode step in an nsys trace.
- Change: a Triton split-K bf16 GEMM for M ≤ 16.
- Keep when porting: the Triton path runs only for bf16, 2-D input, no bias and M ≤ 16;
  everything else calls `F.linear`.
- Measured: GPU unit test at M=8: max abs error vs fp32 0.4999 (`F.linear`: 0.5000). Before
  E006c the compiled graph never called it (see E006c).
- Written by: Grok.

### E006b GDN spec decode path uses views instead of copies

- Switch: none; on when applied.
- Files: `qwen_gdn_linear_attn.py` (split packed qkv into `(1, seq, heads, dim)` views),
  `vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` (token and head
  strides address non-packed views).
- Problem: the spec decode path made contiguous copies of q, k, v each step.
- Change: pass strided views; the fused sigmoid gating kernel takes the strides.
- Keep when porting: the KDA path keeps packed pointer math (its callers pass contiguous
  tensors); the last-dim stride must be 1 (unit-stride vector load).
- Measured: together with E006a/c, see the table above.
- Written by: Grok.

### E006c Run-time dispatch for the small-M GEMM

- Switch: `VLLM_E006_SMALL_M=0` routes back to `F.linear`, read inside the op at run time.
- Files: `vllm/model_executor/layers/mamba/gdn/small_m_bf16_gemm.py` (adds the custom op
  `torch.ops.vllm.small_m_bf16_linear`), `linear.py`, `qwen_gdn_linear_attn.py`.
- Problem: E006a's `x.shape[0] <= 16` check sat in `apply`. torch.compile traces the general
  graph at `max_num_batched_tokens` with symbolic shapes, so the check was decided at trace
  time and the compiled graph always called `F.linear` (no `_small_m_splitk_kernel` in the
  nsys trace).
- Change: register the GEMM as a custom op that decides at run time, so each CUDA graph
  captured per batch size takes the Triton path when M ≤ 16. The switch is read inside the
  op because 0.33's AOT compile cache keys on source, not on environment variables; a switch
  read at trace time would be frozen into a cached graph.
- Keep when porting: the op's fake implementation returns shape (M, N); the dispatch and the
  switch stay inside the op.
- Signs it is off or broken: in nsys `in_proj_ba` still shows
  `cutlass_80_wmma_tensorop_bf16_s161616gemm`; decode step back near 21.2 ms.
- Measured (2026-11-04): decode step 21.15–21.4 (switch off) → 19.74–19.91 ms (on); decode
  logit KL vs off 4.1e-4, against a same-build run-to-run floor of 1.7e-4 under
  concurrency. Rebuilding the tree or the compile cache alone gives about 4.5e-4.
- Written by: Claude.

### E031 64-token prefix-cache hits on the hybrid stack (plus a CoW block-copy fix)

- Switch: off unless both `VLLM_E031_SWA_FINE_HITS=1` and `--prefix-match-unit 64` are set.
  `VLLM_E031_DEBUG=1` adds hit / copy-on-write / tail-key / Mamba-slot logs and a byte check of
  every per-layer tensor after the first `VLLM_E031_DEBUG_VERIFY_N` (40) block copies.
- Files: `vllm/v1/core/single_type_kv_cache_manager.py` (`SlidingWindowManager` fine-grained
  lookup and prompt-tail partial key), `vllm/v1/worker/utils.py` (`copy_kv_cache_blocks_inplace`),
  `vllm/v1/worker/mamba_utils.py` (debug log only).
- Problem: agent-loop TTFT cycled between about 200 and 900 ms with the distance of the previous
  prompt from a multiple of the 1600-token block, because prefix hits landed only on the block
  grid. vLLM 0.33 has `--prefix-match-unit` with prompt-tail Mamba states, but fine-grained hits
  were switched off because the DFlash drafter's sliding-window manager does not support them.
  Turning them on exposed a second bug: a hit that resumes mid-block copies the tail block
  first, and the copy de-duplicated per-layer tensors by start address. With the E005 grouping
  the GDN state view and the attention/drafter KV view of one layer slot start at the same
  address, so the KV view was skipped and the resumed request read partly zeroed KV (KL vs a
  full recompute 1.2e-2, 13x the concurrency noise floor).
- Change: no kernel change. The scheduler already splits the prefill at the prompt's last
  64-token boundary and keeps the Mamba state there; the drafter's sliding-window group now
  searches final lengths on the 64-token grid and registers the prompt-tail key like full
  attention. The block copy de-duplicates by (address, shape, stride, dtype).
- Keep when porting: with the switch and flag unset the behaviour is the stock one (the copy
  fix only runs when copy-on-write happens). DFlash does not drop an EAGLE block, so tail keys
  and Mamba tail states sit at floor((P-1)/64)*64. Conversations that rewrite earlier messages
  fall back to the block grid.
- Measured (2x RTX 3090, replay of four stored agent chains, max_tokens 1): 29.5K-token chains
  with a fixed system prompt and tools p50 796 / 805 -> 230 / 229 ms, p90 1,247 / 948 -> 538 /
  497 ms; rewriting and short chains unchanged. After the fix: the same prompt sent twice
  (second send resumes mid-block) is bitwise identical; a mid-block GPU hit extended by LMCache
  chunks is bitwise identical to a fresh recompute; 64-grid hits vs recompute KL 6.7e-4 against
  a 9.4e-4 concurrency noise floor; drafter acceptance 0.242 vs 0.241.
- In our production since 2026-11-13 (live check: a prompt extended by a few words hit at
  11,456 and 8,704 tokens, both mid-block on the 64-token grid).
- Written by: Claude (host).

### E042 Triton 3D split-KV over the sliding window for the DFlash2 drafter

- Switch: `VLLM_TRITON_SWA_3D=1`, read once at import. Unset or any other value = upstream.
  Applies on top of E003.
- Files: `vllm/v1/attention/ops/triton_unified_attention.py` (module flag `_TRITON_SWA_3D`,
  new `_cast_kv_tile_sw_fp8_fast`, constexpr `SPLIT_SWA_3D` in `kernel_unified_attention` and
  `reduce_segments`, `use_swa_3d` in `unified_attention`);
  `vllm/v1/attention/ops/triton_attention_helpers.py` (`compute_tile_loop_bounds` takes
  `SPLIT_SWA_3D` and `NUM_SEGMENTS_PER_SEQ`).
- Problem: upstream turns the 3D (split-KV) path off when `max_seqlen_q > 1` and the attention
  is not causal. The DFlash2 drafter is non-causal with 8 queries per request and a
  2,048-token sliding window, so it always ran the 2D path.
- Change: `use_swa_3d` forces `use_3d` when all of these hold: switch on, sliding window > 0,
  not rswa / mm_prefix / per-seq causal / tuned large head / batch invariant,
  `max_seqlen_q <= MAX_3D_QUERY_LEN` (8), the four split-K scratch buffers exist,
  `num_seqs * cdiv(max_seqlen_q, BLOCK_Q) <= seq_threshold_3D`, and the scratch rows and numel
  are large enough. With `SPLIT_SWA_3D` the segments split only the tiles inside the window
  (`[tile_start, tile_end)`), not the whole `seq_len`; the early return for segments past
  `seq_len` is skipped, so empty segments run the epilogue and write -inf, and
  `reduce_segments` uses an all-true segment mask. The 3D launch uses `TILE_SIZE_PREFILL`
  instead of `TILE_SIZE_DECODE`, and `reduce_segments` the same tile size. With E003's
  software fp8 KV (`KV_QUANT_MODE == 1`, uint8 cache) `scale * 256` is loaded once outside the
  tile loop and `_cast_kv_tile_sw_fp8_fast` decodes e4m3 with 16-bit shifts.
- Keep when porting: any failed condition returns to upstream's 2D/3D choice. The fast fp8
  decode runs only for `KV_QUANT_MODE == 1` with a uint8 cache; other KV types use
  `_cast_kv_tile`. `(b & 0x7F) == 0x7F` decodes to NaN, the same rule as E003's
  `_decode_e4m3fn`. The query must not be fp8 (`tl.static_assert`). The switch is read at
  import, so a new value needs a process restart.
- Signs it is off or broken: E042 has no log line of its own; the API server prints
  `Unknown vLLM environment variable detected: VLLM_TRITON_SWA_3D`. Broken: drafter acceptance
  drops, or the c1 step returns to its switch-off value on the same workload. A Triton
  compile error at CUDA graph capture is the sign inferred for a constexpr mismatch; that
  error was not seen in a run. The kernel test fails when 3D versus 2D or versus the fp32
  reference exceeds 2e-2, or the output is not finite.
- Measured (2026-11-28, 2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, no LMCache):
  - Kernel test, 12 cases (window 2048, seq_lens 16 to 65,536, q 1 and 8, causal and
    non-causal; 3D vs 2D vs fp32 reference, limit 2e-2): all pass. Per drafter attention
    layer, upstream 2D → E042 3D: c1 ctx 4K 128.0 → 21.4 µs, c4 ctx 4K 138.3 → 43.4 µs, c4 ctx
    16K 120.9 → 44.5 µs, ctx 512 32.7 → 9.2 µs.
  - Engine, only together with E043 (run record E044, step probe, 300 tokens, code / prose /
    mixed × 2): c1 short prompts 18.09–18.24 → 17.88–18.00 ms; c4 23.59–24.67 →
    23.84–24.86 ms (0.2–0.3 ms slower, as the record notes); 8.8K-token prompt c1 19.05 / 19.03
    → 18.45 / 18.46 ms (2 runs). E042 and E043 were not measured apart.
  - Output: not bitwise identical. E042 + E043 vs the series without them: decode-logit KL
    3.17e-4, top-1 agreement 0.9948 over 582 positions (6 prompts × 128 greedy tokens), between
    the 1.72e-4 and 4.5e-4 reference levels. No separate number for E042. The target model ran
    FlashInfer and the drafter Triton in this run; that E042 only changes drafter acceptance is
    our inference, not checked apart.
- Written by: Gemini (Antigravity CLI); measured by Claude (host).
- Upstream status: not checked.

### E043 One-wave split-K and fused reduce for the small-M GEMM

- Switch: `VLLM_E006_FAST=1`, read once at import. Unset = E006c as before.
  `VLLM_E006_FAST_SPLIT_K=<int>` (default 80) sets the split count.
- Files: `vllm/model_executor/layers/mamba/gdn/small_m_bf16_gemm.py` (constants `FAST_BLOCK_N`
  and `FAST_BLOCK_K` = 64, `FAST_SPLIT_K_DEFAULT` = 80; module flags `_E006_FAST`,
  `_E006_FAST_SPLIT_K`; new Triton kernels `_small_m_splitk_fast_kernel` and
  `_small_m_splitk_reduce_kernel`; new `small_m_bf16_linear_fast`; E006c's custom op body
  `_small_m_bf16_linear_op` calls it when the switch is on).
- Problem: E006a's GEMM for `in_proj_ba` (M ≤ 16, N=48, K=5120) ends with two PyTorch kernels
  (`torch.sum` and `.to(bf16)`) and launches 96 CTAs on the 3090's 82 SMs.
- Change: `sk = max(1, min(split_k, cdiv(K, 64)))`, `k_per = cdiv(K, sk)`. At K=5120: sk=80,
  `EXACT_SINGLE_TILE` holds and each CTA does one 64-wide K tile without a loop; grid
  (cdiv(N, 64), sk) = 1 × 80 CTAs. The first kernel writes fp32 partial sums to
  `partial[sk, M, n_pad]`; the second kernel sums the sk rows per (m, n-block) with `tl.sum`,
  adds the bias if any, and stores the output dtype.
- Keep when porting: the Triton path runs only for bf16, 2-D input, matching K, 0 < M ≤ 16,
  N > 0; everything else calls `F.linear`. `VLLM_E006_SMALL_M=0` still wins: the op checks
  it before the E043 switch. The dispatch stays inside E006c's custom op (see E006c).
  `partial` is a new `torch.empty` per call. A large `VLLM_E006_FAST_SPLIT_K` is clamped to
  `cdiv(K, 64)` (80 at K=5120). When K is not a multiple of 64 the kernel loops over K. 80 was
  chosen for the 82 SMs of a 3090.
- Signs it is off or broken: no log line of its own; the API server prints
  `Unknown vLLM environment variable detected: VLLM_E006_FAST`. In nsys, E043 shows
  `_small_m_splitk_fast_kernel` and `_small_m_splitk_reduce_kernel`; E006a's
  `_small_m_splitk_kernel` means the switch did not take effect; E006c's signs mean the whole
  small-M path is off.
- Measured (2026-11-28, 2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, no LMCache):
  - Kernel test: passes against an fp32 reference (limit 0.125). CUDA graph time per call,
    E006a → E043: M=8 6.34 → 3.09 µs, M=16 6.58 → 3.18 µs.
  - Engine: only together with E042, see the E042 card (run record E044).
  - nsys step anatomy (run record E054, one request): the `in_proj_ba` class reads 137.3 /
    136.8 µs per step without the v2 switches and 214.0 / 211.8 µs with all of them (short /
    64K prompt). The class does not hold the same kernels in the two arms: with E043 it holds
    both E043 kernels, without it only E006a's kernel, while `torch.sum` and `.to(bf16)` fall
    outside the class rule. This is not a before/after for E043, and the record does not
    explain the opposite direction to the kernel test.
  - Output: not bitwise identical (fp32 reduction order changes). Only the combined E042 + E043
    number exists: KL 3.17e-4 over 582 positions, see E042.
- Written by: Gemini (Antigravity CLI); measured by Claude (host).
- Upstream status: not checked.

### E044 NVFP4 copy of the target lm_head for the DFlash drafter

- Switch: `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4`. `fp8` is also accepted but needs SM89 or newer,
  so on a 3090 only `nvfp4` works. Unset or empty = the drafter shares the target's bf16
  lm_head (upstream). The speculative-config field `draft_lm_head_quantization`, when set,
  takes precedence over the variable.
- Files: `vllm/config/speculative.py` (`"dflash"` added to the methods allowed with
  `draft_lm_head_quantization`); `vllm/v1/worker/gpu/spec_decode/dflash/utils.py`
  (`load_dflash_model`); `vllm/v1/spec_decode/llm_base_proposer.py` (`_maybe_share_lm_head`,
  V1 path; MTP's `shared_head.head` gets the same head).
- Problem: the drafter shares the target's bf16 lm_head. In the nsys step anatomy of run
  record E054 (one request, short prompt) the bf16 lm_head class takes 2,890.2 µs per step
  with two calls (target and drafter) and 1,446.2 µs with all v2 switches on (target only).
- Change: no kernel code. When the drafter shares the target lm_head and a quantization is
  set, the drafter gets the result of upstream's `quantized_lm_head_copy(target_lm_head, value)`
  (`vllm/model_executor/layers/quantization/online/lm_head.py` in 0.33.0) as its lm_head. On
  SM86 the NVFP4 copy runs as W4A16 on Marlin (start log below). The target keeps its bf16
  lm_head, and every draft is still verified by the target.
- Keep when porting: values other than `fp8` and `nvfp4` raise `Unsupported draft lm_head
  quantization`. The source lm_head must be unquantized fp16/bf16 without bias (upstream
  check). If the drafter has its own lm_head, the variable is ignored and the config field
  raises. The copy costs GPU memory: 357.6 MB per GPU in the unit test, and the KV pool fell
  from 489,333 to 470,666 tokens (−18,667). Our server log shows the V2 model runner, so the
  `dflash/utils.py` site is the one that runs; the V1 site was not exercised.
- Signs it is off or broken: on: one line per rank, `Quantized a nvfp4 copy of the lm_head
  (124160 x 5120 per rank).`, plus upstream's `Using MarlinNvFp4LinearKernel for NVFP4 GEMM`
  and the warning `Your GPU does not have native support for FP4 computation ...`. Off: no
  such line and a KV pool near 489,333 tokens. Broken: `Unsupported draft lm_head
  quantization` or `Quantizing an lm_head copy needs an unquantized fp16/bf16 lm_head without
  bias` at start; acceptance far below the numbers below.
- Measured (2026-11-28, 2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, no LMCache):
  - Unit test: lm_head time at M=7 / 14 / 28: 1.446 / 1.456 / 1.488 → 0.420 / 0.436 / 0.519
    ms; cosine 0.9956 against bf16; top-1 100% on the test hidden states.
  - Engine (run record E044, E042 + E043 on in both arms): c1 short prompts 17.88–18.00 →
    16.85–16.98 ms; 8.8K-token prompt c1 18.45 / 18.46 → 17.40 / 17.48 ms (2 runs).
  - 37 real requests (run record E044, c1, max_tokens 256): acceptance length greedy 3.283 →
    3.218 (22 lower, 9 higher, 6 equal), sampled 3.155 → 3.108 (19 lower, 15 higher);
    aggregate decode tok/s greedy 171.3 → 177.7, sampled 162.8 → 160.3; median decode tok/s
    sampled 182.3 → 206.0.
  - Output: the target's output distribution is unchanged by construction (drafts are
    verified by the target); only acceptance changes. Measured with E042 + E043 included, vs
    the series without the three: KL 3.09e-4, top-1 0.9915 over 473 positions. Greedy outputs
    of the 37 requests: 19/37 identical with E044 on vs off; the record does not separate the
    causes.
- Written by: Gemini (Antigravity CLI); measured by Claude (host).
- Upstream status: the copy function is upstream's; in 0.33.0 `draft_lm_head_quantization`
  is allowed only for `eagle`, `eagle3` and `mtp`. We did not check newer versions.

### E045 Local argmax across TP ranks for DFlash draft tokens

- Switch: `VLLM_DFLASH_LOCAL_ARGMAX=1`. Unset = upstream: the drafter all-gathers the full
  logits and then takes the argmax.
- Files: `vllm/model_executor/models/qwen3_dflash.py` (`DFlashQwen3ForCausalLM.get_top_tokens`);
  `vllm/v1/worker/gpu/spec_decode/speculator.py` (`DraftModelSpeculator.__init__`, V2 path);
  `vllm/v1/spec_decode/llm_base_proposer.py` (`SpecDecodeBaseProposer.__init__`, V1 path).
- Problem: vLLM 0.33.0 already has `use_local_argmax_reduction` and
  `LogitsProcessor.get_top_tokens` (`vllm/model_executor/layers/logits_processor.py`): each
  rank takes its local argmax and only (value, index) pairs are exchanged. The DFlash model
  class has no `get_top_tokens`, so the drafter could not use it.
- Change: `get_top_tokens` calls `self.logits_processor.get_top_tokens(self.lm_head,
  hidden_states)` and, when `draft_id_to_target_id` is set, returns
  `top + draft_id_to_target_id[top]`. With the switch on, `use_local_argmax_reduction` is also
  true for method `dflash` when `draft_sample_method` is not `"probabilistic"`; the V2 site
  also requires `enable_adaptive_verification` off.
- Keep when porting: greedy drafting only. The two sites differ (V1 has no
  `enable_adaptive_verification` condition); our server runs the V2 model runner, so the
  `speculator.py` site is the one in effect. With `draft_sample_method` set to
  `probabilistic` the switch does not enable the path. Upstream raises when
  `use_local_argmax_reduction` and probabilistic sampling are both on. Upstream
  `get_top_tokens` rejects a non-positive logits scale and applies tanh when the drafter
  sets a soft cap. The offset form of `draft_id_to_target_id` follows other upstream
  drafters; recheck its meaning in a new version.
- Signs it is off or broken: on: one line per rank, `Using local argmax reduction for draft
  token generation (communication: O(2*tp_size) vs O(vocab_size)).` Off: no such line.
  Broken: `use_local_argmax_reduction is enabled but draft model ... does not implement
  get_top_tokens()` at start (the `qwen3_dflash.py` hunk is missing); decode logits differ from
  switch off.
- Measured (2026-11-28, 2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, no LMCache; run record
  E047, E042–E044 and `VLLM_GDN_DECODE_KERNEL=triton` on in both arms):
  - c1 short prompts 16.53–16.65 → 16.48–16.59 ms; c4 prose / mixed 22.01–22.35 →
    21.98–22.19 ms, within the run-to-run spread; 8.8K-token prompt c1 17.01 / 17.07 → 17.05 /
    17.02 ms, 66 / 66 steps.
  - Output: bitwise identical. KL 0 over 768 positions (6 prompts × 128 greedy tokens); the
    8.8K-token greedy output has the same hash. The task notes name the order of ties between
    shards as the only possible difference.
- Written by: Gemini (Antigravity CLI); measured by Claude (host).
- Upstream status: upstream has the local argmax path; the DFlash model lacked
  `get_top_tokens` in 0.33.0. We did not check newer versions.

### E046 Text-only fast path in prepare_inputs_embeds

- Switch: `VLLM_FAST_TEXT_EMBEDS=1`, read once at import. Unset = upstream multimodal merge
  path.
- Files: `vllm/v1/worker/gpu/model_states/default.py` (module flag `_FAST_TEXT_EMBEDS`, fast
  path in `DefaultModelState.prepare_inputs_embeds`); `vllm/v1/worker/gpu/mm/encoder_runner.py`
  (new `EncoderRunner.get_text_only_inputs_embeds`).
- Problem: the model accepts image inputs (`supports_mm_inputs`), so every step runs the
  multimodal merge, text only or not. Run record E026 (2026-11-04) measured `prepare_inputs_embeds` at 248 µs
  (c1) and 304 µs (c4) of CPU time after the sync. Upstream's `gather_mm_embeddings` allocates
  a pinned bool mask every step, also when all requests are decoding.
- Change: the fast path runs when the switch is on, `scheduled_encoder_inputs` is empty, and
  either (the model is not realtime and every request has `num_computed_tokens >=
  prefill_len`) or no request has entries in `encoder_cache.mm_features`. It then calls only
  `embed_input_ids` and writes into the preallocated `inputs_embeds` buffer; it skips
  `execute_mm_encoder`, `gather_mm_embeddings`, `mm_pruner.recompute`, `apply_staged_writes`
  and `get_inputs_embeds`.
- Keep when porting: the first branch of the condition relies on image embeddings of a
  non-realtime model sitting inside the prompt, as upstream's `gather_mm_embeddings` assumes.
  Upstream adds `draft_lookahead` to `num_computed_tokens` before its check; E046 does not, so
  its check is stricter. The EVS pruner steps are skipped on the fast path; upstream also runs
  them only when there are media embeddings.
- Signs it is off or broken: no log line of its own; the API server prints `Unknown vLLM
  environment variable detected: VLLM_FAST_TEXT_EMBEDS`. Broken: an image request answers
  differently from switch off under greedy decoding; text-only decode logits differ from
  switch off.
- Measured (2026-11-28, 2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, no LMCache; run record
  E047, E042–E045 and `VLLM_GDN_DECODE_KERNEL=triton` on in both arms):
  - No measurable step change: c1 short prompts 16.48–16.59 → 16.50–16.75 ms; c4 within the
    run-to-run spread.
  - Output: bitwise identical on text. KL 0 over 768 positions. Image check (one image, two
    images, an image in the history followed by text, an image request inserted while a text
    request decodes): greedy outputs 5/5 identical with E046 off vs on. With all v2 switches on
    (E047 included) 3/5 texts differ from that run and read normally.
- Written by: Gemini (Antigravity CLI); measured by Claude (host).
- Upstream status: not checked.

### E047 GDN short prefill through the in-place recurrent kernel

- Switch: `VLLM_GDN_SHORT_PREFILL_MAX=<tokens>`, read once at import (we use 256). Unset or 0
  = upstream.
- Files: `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` (module constant
  `_GDN_SHORT_PREFILL_MAX`, `use_short_recurrent_prefill` and the prefill branch in
  `QwenGatedDeltaNetAttention._forward_core`);
  `vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` (new constexprs
  `HAS_INIT_MASK` and `PREFILL_FINAL_ONLY` in `fused_sigmoid_gating_delta_rule_update_kernel`;
  new arguments `has_initial_state` and `prefill_final_only` in
  `fused_sigmoid_gating_delta_rule_update`).
- Problem: a short prefill (a few new tokens on a cached prompt) runs the chunked FLA path,
  more than ten ops per GDN layer. Run record E032 measured about 60 ms for a small prefill
  step, bound by CPU kernel launches.
- Change: the short path runs when `num_prefills > 0`, the threshold is > 0,
  `attn_metadata.flashinfer_checkpoint_plan is None`, and `num_prefill_tokens` (the sum over
  all prefills in the step) is at most the threshold. It skips `fused_post_conv_prep`, calls
  `rearrange_mixed_qkv`, then `fused_sigmoid_gating_delta_rule_update(...,
  initial_state=ssm_state, inplace_final_state=True, ssm_state_indices=prefill_state_indices,
  use_qk_l2norm_in_kernel=True, has_initial_state=prefill_has_initial_state,
  prefill_final_only=True)`; gating and l2norm run inside the kernel. With `HAS_INIT_MASK`
  the kernel loads the initial state only where `has_initial_state` is nonzero, else starts
  from 0 (the chunked path zeroes those rows). With `PREFILL_FINAL_ONLY` the state stays in
  registers over all tokens and is written once, to the slot it was read from. Otherwise the
  upstream chunked or FlashInfer checkpoint path runs unchanged.
- Keep when porting: the path needs `flashinfer_checkpoint_plan is None`; on SM86 GDN prefill
  runs on Triton/FLA and the plan is always None. Reads and writes use the same
  `prefill_state_indices`, as upstream 0.33.0 does; a version that reads and writes different
  slots would break the in-place write. The threshold is a per-step sum, so two short
  prefills in one step that add up past it take the upstream path. The FLA file is vendored
  and is replaced whole when upstream syncs FLA.
- Signs it is off or broken: no log line of its own; the API server prints `Unknown vLLM
  environment variable detected: VLLM_GDN_SHORT_PREFILL_MAX`. Off: short-increment TTFT does
  not drop as below. Broken: continuing one prompt differs from a cold compute of the same
  prompt (the record infers a state written into the wrong slot; that mismatch was not seen
  in these runs). A Triton compile error at a very small `num_prefill_tokens` means the new
  constexpr did not compile.
- Measured (2026-11-28, 2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, no LMCache):
  - Kernel test, 7 cases against the chunked path: max |o| difference ≤ 3.7e-4, |h| ≤ 3.9e-3.
    48-layer GDN prefill time: T=16 26.8 → 3.5 ms, T=128 27.9 → 6.8 ms, T=256 26.5 → 13.5 ms.
  - Engine (run record E047, E042–E046 and `VLLM_GDN_DECODE_KERNEL=triton` on in both arms,
    median of 3): TTFT, 39 new tokens 54.9 → 30.8 ms; on a 9,856-token cached prefix +61
    66.6 → 49.9, +85 124.8 → 82.2, +131 154.4 → 106.2, +160 157.5 → 109.4 ms; warm 8.8K c1
    TTFT 68 → 42 ms; c1 decode step 16.58–16.66 ms, unchanged.
  - Long contexts (run record E054, all of E042–E047 vs none, median of 3): +50 tokens at
    16K / 64K / 128K 127.8 / 154.3 / 216.0 → 86.2 / 127.7 / 197.7 ms; +200 tokens 166.0 /
    245.3 / 321.5 → 151.2 / 216.0 / 325.8 ms; +4K and +8K change by less than 1%.
  - Output: not bitwise identical with the switch on: KL 4.08e-4, top-1 0.9914 over 464
    positions, between the 1.72e-4 and 4.5e-4 reference levels. With the switch off the
    patched code matches the code before it: KL 0 over 768 positions.
  - Not verified: a run with LMCache connected; a short prefill arriving while another
    request decodes.
- Written by: Gemini (Antigravity CLI); measured by Claude (host).
- Upstream status: not checked.

### E052 Target decode plan without waiting for the GPU

- Switch: `VLLM_E052_PLAN_NO_WAIT=1`, read once at import. Unset = upstream: every decode step
  waits for the GPU in `seq_lens.cpu()`.
- Files: new `vllm/v1/attention/backends/meow_e052.py` (`ON`, `REAL_STEP`, `candidates`,
  `plan_span_words`, `WrapperState`, Triton kernel `_e052_select_kernel`, `plan_slots`,
  `select`, `Guard`, `count`); `vllm/v1/attention/backends/flashinfer.py`
  (`FlashInferMetadataBuilder.build` asks `_e052_candidates` before the sync; new
  `_e052_plan_decode`; upstream's decode plan moved unchanged into
  `_e052_original_decode_plan`); `vllm/v1/worker/gpu/model_runner.py` (sets
  `REAL_STEP` around `prepare_attn` on real, non-dummy steps); new
  `vllm/v1/worker/gpu/meow_step_timing.py` (step timing marks from E026, off unless
  `VLLM_MEOW_STEP_TIMING` names a folder; imported by the other files).
- Problem: with speculative decoding the FlashInfer metadata build calls
  `seq_lens.cpu()` under `gpu_sync_allowed()` (`v1/attention/backends/flashinfer.py:1678-1679`
  in 0.33.0). Run record E026 (2026-11-04) measured the CPU waiting there 16.4 ms per step, and
  a GPU-clock gap of 875 µs from the drafter's last event to the next graph replay.
- Change: the CPU knows only an upper bound U of each request's KV length
  (`seq_lens_cpu_upper_bound`); the true length lies in [U−K, U] (K = 7 drafts). The
  FlashInfer plan uses only page counts per request, so each request has one candidate page
  count, or two when that range crosses a page boundary (`candidates`). Every combination is
  planned before the sync into its own 64 KB GPU slot (`MAX_SLOTS` = 16; more combinations =
  upstream path). Each plan's `_plan_info` must equal the first one recorded, else upstream
  path. `_e052_select_kernel` reads the true `seq_lens` on the GPU, writes
  `paged_kv_indptr` and `paged_kv_last_page_len`, and copies the matching slot into the
  wrapper's int workspace; `paged_kv_indices` is filled by upstream's
  `_copy_page_indices_kernel` from the GPU indptr. Only real, pure-decode, FA2 native decode
  steps with a CUDA graph, equal query lengths per request, an upper bound and an already
  planned wrapper take this path; other steps sync as upstream and count a `fallback_*`
  reason.
- Keep when porting: the guard acts after the fact. The kernel sets a GPU flag when a true
  page count is outside its candidates; the CPU reads it on a later step without waiting,
  logs an error and turns the path off for good, and the step or steps before that check have
  already used a wrong plan. The bound U − true length ≤ 7 is inferred from scheduler source
  (async scheduling keeps at most 2 steps in flight), not proven; 0 guard errors were logged
  in our runs. Correction 2026-11-29: in production the guard fired once, on rank 1 only
  (2026-11-28 20:44); the cause was the TP rank KV-length desync described under E058, not
  the bound. The page size was 64 in our runs. The code uses private FlashInfer wrapper
  fields (`_int_workspace_buffer`, `_pin_memory_int_workspace_buffer`, `_plan_info`,
  `vllm_first_call`) and the plan-info layout of flashinfer_python 0.7.2.post1; a plan span
  above 64 KB raises in `WrapperState`. Each worker compiles one Triton kernel on its first
  fast step (81.6 ms in a test).
- Signs it is off or broken: on: per rank `E052 plan-without-wait: new wrapper bs=<n>
  span=<B> B plan_info=(...)` once per CUDA-graph decode wrapper, and `E052 plan-without-wait:
  page_size=64 stats={...}` at the 1st fast step and every 2,000 after. Broken: `E052: a
  request's true page count was outside its candidates; the step(s) since the last check used
  a wrong plan. Plan-without-wait is now off.`; in the stats, `bad` > 0, `pin_waits` large
  (the design expects 0), or few `fast` against many `fallback_*`; decode logits differ
  from switch off.
- Measured (2026-11-28, 2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, no LMCache):
  - Without the engine (run record E052): 248 cases with 1–3 requests and all 4,096
    acceptance combinations with 4 requests: plan fields equal, captured attention graph
    output bitwise equal, new path taken in every case.
  - Engine, same tree on vs off, machine load 4.8–8.3 (run record E052): c1 step median 18.20
    → 17.625 ms (6 runs each); c4 per request-step 6.70 → 6.395 ms; GPU-clock gap from drafter
    end to target forward 675.8 → 104.4 µs at 1 request (1,480 / 1,475 steps), 782.3 → 128.0
    µs at 4 requests (476 / 480 steps).
  - One decode request at 16K / 64K / 128K (run record E054): −0.47 / −0.52 / −0.52 ms per
    step; with E053 −0.90 / −1.00 / −0.93 ms; E052 + E053 on top of E042–E047 −0.93 / −1.01 /
    −0.94 ms.
  - Output: bitwise identical. Run record E052: 1,967 tokens, top-1 1.0, KL 0, no divergence
    in 6 prompt types. Run record E054: 2,004 tokens, KL 0, same output hash and acceptance
    length as switch off.
  - Not verified: LMCache connected, preemption, more than 4 requests.
- Written by: Claude (subagent); measured by Claude (host).
- Upstream status: not checked.

### E053 Whole-column Marlin launch for small-M W4A16 GEMMs (extension library)

- Switch: `VLLM_MEOW_MARLIN_WC=1` plus `VLLM_MEOW_MARLIN_LIB=<path to meow_wc.so>`. The patch
  does nothing unless both are set and the library loads: with the switch unset, the file
  missing or the load failing, every call goes to upstream `torch.ops._C.marlin_gemm`.
- Files: `vllm/model_executor/layers/quantization/utils/marlin_utils.py` (`_MEOW_WC_STATE`,
  `_meow_wc_op`, and the dispatch in `_marlin_gemm`, the body of the `marlin_gemm` custom op).
  The library is built from [`ext/meow_wc/`](ext/meow_wc/): `fetch_sources.sh` downloads the
  ten upstream v0.33.0 files listed in `SOURCES.txt` and checks their sha256; `make_wc.py`
  writes `marlin_wc_host.cu`, `kernels_wc.cu` and `kernel_selector.h` from upstream
  `marlin.cu`; `build.sh` compiles them (needs `CUDA_HOME` and `TORCH`; about 20 to 40 s);
  `SHA256SUMS` lists the hashes.
- Problem: the int4 GEMMs are the largest class in a decode step. Run record E054, nsys,
  one short request: 10,322.4 µs of int4 GEMM inside a 15,858.5 µs step with every v2
  switch on, and 10,302.4 µs inside a 19,212.6 µs step with them off (65.1% and 53.6% of
  those class walls; arithmetic on the class times in
  [step-anatomy.md](../../results/step-anatomy.md)).
  For decode sizes (M ≤ 8) run record E049
  measured a launch rule in which each block owns whole output
  columns over all of K (grid = N / thread_n, one slice, no barrier, no global reduction),
  with the kernel templates unchanged; its kernel-level estimate was −0.51 ms per step.
- Change: Python decides once per process, at the first `marlin_gemm` call: switch on and
  `VLLM_MEOW_MARLIN_LIB` a file → `torch.ops.load_library`, op `torch.ops.meow_wc.gemm`, info
  log; any exception → one warning and the upstream op. Calls with bf16 `a` and `b_scales`,
  `uint4` weights with zero points, no `a_scales` or `global_scale`, not `is_zp_float`, and
  2-D `b_scales` with `b_scales.size(0) * 32 == size_k` (group 32) go to the extension with
  the same arguments; other calls (for example E044's NVFP4 lm_head) go upstream. In C++,
  `make_wc.py` renames upstream's namespace, registers op `meow_wc::gemm` with the schema of
  `_C::marlin_gemm`, and calls `meow_wc_rule` in `marlin_mm` after upstream's automatic choice
  (only when thread_k and thread_n are not forced). The rule applies when M ≤ 8 in one
  launch, bf16 in/out/scales, uint4 with zero points, not zp_float, no bias, no atomic add,
  group 32, 4 stages, 3584 ≤ N ≤ 17408, 1024 ≤ K ≤ 17408, N and K divide the tile, and
  `is_valid_config` passes. Config: N/64 ≤ SMs → `thread_config_t{128, 64, 128}`; else
  N/128 ≤ SMs → `{128, 128, 256}`; else `{64, 128, 128}`. Outside the rule the upstream choice
  stays, using the 15 kernel instances upstream generates for this type set.
- Keep when porting: the rule covers only the range E049 measured (N 3584–17408, K
  1024–17408); M = 2–7 takes the rule but its time was not measured. Four concurrent requests
  (M = 32) do not take it. The library is built against one torch (2.14.0+cu132 headers and
  `libtorch*.so`) and `libcudart.so.13`, with sm_80 SASS only (the wheel has no sm_86 Marlin
  cubin either). A new torch major version, CUDA major version, vLLM version (`marlin.cu`,
  `marlin_template.h`) or GPU architecture needs `make_wc.py` and `build.sh` again, then the
  checks below. The `marlin_gemm` Python signature and `_C::marlin_gemm` schema must still
  match.
- Signs it is off or broken: on: one line per rank, `E053 whole-column Marlin on: <path>`.
  Broken or off: `E053 whole-column Marlin off, load failed: ...` (for example `not a file`,
  `undefined symbol`), the engine then runs upstream Marlin; no `on` line on both ranks; step
  time back at the switch-off value. The API server prints `Unknown vLLM environment
  variable detected` for both variables.
- Measured (2026-11-28, 2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, no LMCache):
  - Kernel level: against E049's rule build 20/20 `torch.equal` (5 production shapes and 5
    4-rank shapes × M 8 and 1); outside the rule 24/24 `torch.equal` against the wheel;
    per-call time within 0.34 µs of the rule build; switch states off / on / bad library 12/12
    each.
  - Engine (run record E054, one decode request): 16K / 64K / 128K −0.29 / −0.46 / −0.40 ms
    per step; c1 short prompts 18.33–18.36 → 17.92–17.97 ms.
  - Output: on the shapes the rule covers, the engine layer is not bitwise identical to
    the wheel at small M. Layer check of 2026-11-28 (12 rows): the
    layer matches the extension on every row. Against the wheel, gate_up (K=5120, N=17408):
    M=1 differs in 19 elements, max abs 0.015625; M=8 differs in 133 elements, max abs
    0.0078125; M=16 and M=32 identical. out_o (K=3072, N=5120): M=1 differs in 1 element,
    max abs 0.000244140625; M=8 differs in 16 elements, max abs 0.00390625; M=16 and M=32
    identical. N=2048, outside the rule, is identical at M=1, 8, 16 and 32. On the two
    shapes the rule covers, M ≥ 16 is identical. The check stores the count of differing
    elements and the largest absolute difference, not the output values, so the M=1 and
    M=8 differences are not stated in bf16 ulp here. Engine: KL 4.16e-4, top-1 0.9925 over
    797 tokens, about the 4.5e-4 reference level for a tree or compile-cache change.
  - Public build flow (trial 2026-11-28): the three source files the public flow generates
    have the same sha256 as the sources the production library was built from. The rebuilt
    `.so` loads. Its sha256 differs from the production library, and it was not run on a GPU.
- Written by: Claude (subagent); measured by Claude (host).
- Upstream status: not checked.

### E058 TP ranks use rank 0's draft tokens and sampler results

- Switch: `VLLM_MEOW_TP_SAMPLE_BCAST=1`, read once at import. Unset = upstream: every TP rank
  verifies its own drafts and keeps its own sampler result.
- Files: new `vllm/v1/worker/gpu/meow_tp_bcast.py` (`ON`, `Counters`, `bcast_drafts`,
  `bcast_sampler`); `vllm/v1/worker/gpu/model_runner.py` (import and switch, counters in
  `__init__`, `bcast_sampler` just before `sample()` returns, `bcast_drafts` after the real
  step's `propose()`; the dummy-run `propose()` is untouched).
- Problem: in the V2 model runner each TP rank keeps its draft tokens on the GPU
  (`req_states.draft_tokens`) and verifies them itself, while the scheduler follows rank 0.
  Each rank also compiles and stores its own Inductor kernels
  (`torch_aot_compile/<hash>/rank_{0,1}_0`), and the two ranks' fused add+RMSNorm kernels
  (hidden size 5120) can end up with different reduction blocks, R0_BLOCK 2048 on one rank
  and 8192 on the other: a different fp32 summation order, last-bit differences. In the
  target model the next all-reduce removes them (target hidden states were bit-identical
  across ranks in every run). The DFlash2 drafter uses them past its collectives:
  `DFlashGroupedConv.finish()` applies coefficients that `prepare()` computed from the rank's
  own normed hidden state before the attention / MLP all-reduce, and the replicated
  `CandidateSelector` scores and greedy walk follow the final norm. On a near-tie (top-2
  margin exactly 0 on 0.24–0.32% of walk steps) the ranks pick different drafts; when the
  differing draft falls inside the accepted run, the ranks accept different counts and rank
  1's KV length stays off for the rest of the request, its attention heads read wrong
  positions, and the reply degenerates. Nothing errors. Whether a compile is affected is
  luck: the same cache key compiled twice came out rank-consistent once and inconsistent
  once. `TORCHINDUCTOR_DETERMINISTIC=1` does not help with released torch up to 2.15.0: the
  first Dynamo frame resets the flag (pytorch/pytorch#198563, fixed on main).
- Change: after `propose()` rank 0's `draft_tokens` `[num_reqs, K]`, and after `sample()` its
  `sampled_token_ids`, `num_sampled` and `num_rejected` (packed into one int64 buffer), are
  broadcast on the TP group (NCCL `broadcast`, eager, outside CUDA graphs); the other ranks
  use rank 0's values. Ranks other than 0 first compare their own values (sampler: only the
  slots below `num_sampled`) and count the differences.
- Keep when porting: both broadcasts must run on every rank the same number of times per
  step; a mismatch hangs NCCL instead of raising. The sampler broadcast is skipped when
  `shard_metadata` is set (not our setup). Only the TP group is covered.
- Signs it is off or broken: on: Worker_TP1 alone logs `E058 TP broadcast: steps=1
  sample_steps_differed=0 sample_reqs_differed=0 draft_steps_differed=0 draft_reqs_differed=0`,
  then one line every 2,000 steps with cumulative counts. Broken: no such line with the switch
  set; `sample_steps_differed` rising (another source of rank disagreement); requests that hang
  with both GPUs busy.
- Measured (2× RTX 3090 at 300 W, Ryzen 9 5900X, TP2, LMCache connected, E052 off in the
  record runs, 2–4 concurrent replayed agent conversations of 700–1,200 output tokens):
  - Without E058, per-rank step records: four runs on caches where a drafter RMSNorm kernel
    differs between ranks (6,035–6,569 steps each): target hidden differs on 0 steps, drafter
    hidden on 4,369–5,782, own drafts on 7–14; two runs desynced (55 and 39 consecutive
    differing steps). Two runs on rank-consistent caches (6,738 and 6,768 steps): 0 on every
    field.
  - With E058 on a cache with a mid-layer RMSNorm at 2048 on rank 0 and 8192 on rank 1
    (6,464 steps, per-rank records): own drafts differed on 2 steps; inputs, lengths and
    sampler results after the broadcast differed on 0.
  - Cost: one request, greedy, 300 tokens: 15.85 → 15.93 ms per step (+0.08, two pairs);
    4 requests: no visible change. The greedy single-request runs (6 per build) took the same
    number of steps and accepted the same number of drafts as the build without E058.
  - Production, 2026-11-29 (cache with two drafter RMSNorm kernels at 2048 on rank 0 and
    8192 on rank 1): 2 differing drafts overridden in 2,001 steps at 4 requests, 0 sampler
    differences.
- Tool: [`tools/aot_rank_diff.py`](tools/aot_rank_diff.py) lists, per AOT cache entry, the
  Triton reduction kernels whose reduction block differs between rank 0 and rank 1.
- Written by: Claude (host); measured by Claude (host).
- Upstream status: reported as [vllm-project/vllm#70528](https://github.com/vllm-project/vllm/issues/70528)
  (2026-11-29); the per-rank reduction choice itself is
  [vllm-project/vllm#61053](https://github.com/vllm-project/vllm/issues/61053).

### E059 Per-request refusal-direction removal (uncensored mode)

- Switch: `VLLM_MEOW_ABL_VEC=<.npy holding one direction of 5,120 floats>` loads it; each request
  then picks its strength with `"vllm_xargs": {"meow_abl": a}`, a from 0 to 2 (`true`/`on` = 1).
  Requests without the flag get `MEOW_ABL_DEFAULT` (read at run time, default 0). Unset
  `VLLM_MEOW_ABL_VEC` = upstream: no module is built and every hook is skipped.
- Files: new `vllm/meow_abl.py`; `envs.py` (registers `VLLM_MEOW_ABL_VEC`, which puts it in the
  compile cache key); `model_executor/models/qwen3_next.py` (the decoder layer before
  `post_attention_layernorm` and before it returns, the model forward after the embeddings);
  `model_executor/models/qwen3_5.py` (`Qwen3_5Model.__init__` builds the module);
  `v1/worker/gpu/model_runner.py` (alpha per request at `add_requests`, a per-token buffer filled
  in `prepare_inputs` from the final `query_start_loc`); `v1/engine/input_processor.py` (writes the
  resolved alpha back into `extra_args`, prefixes `cache_salt`).
- Problem: we wanted a normal and an uncensored model name served by one process. An abliterated
  checkpoint (W' = W − r(rᵀW) on every matrix that writes the residual stream) is a second copy
  of the weights: a second server, or a model swap between the two names.
- Change: every write into the residual stream (the embeddings, each attention output, each MLP
  output: 129 sites per step) becomes x − a·r(rᵀx) per token, in fp32, cast back to bf16. At
  a = 1 this is the abliteration W' = W − r(rᵀW) done at run time on the unmodified weights. a
  sits in a module buffer that compiled graphs and CUDA graphs read at replay, so one batch can
  mix both modes; tokens with a = 0 come out unchanged bit for bit. Requests with a ≠ 0 get the
  cache salt prefix `meow-abl<a>`, so the prefix cache and LMCache never hand KV of one mode to
  the other.
- Direction file: [`directions/refusal_dir_orcarouter_fp8.npy`](directions/refusal_dir_orcarouter_fp8.npy)
  (5,120 float32, unit length, 20,608 bytes, sha256
  `1f5cfcf14e306b64e03b463dd85d568134cb9c4a53ee12140b6a7b30e69e758b`). Derived by us on
  2026-11-28 from the weights of `orcarouter/Qwen3.8-27B-Uncensored-FP8` (Apache-2.0) with
  [`directions/extract_refusal_dir.py`](directions/extract_refusal_dir.py): the publisher removed
  one direction from the embedding table and from every residual-writing matrix, so r is the
  eigenvector of the smallest eigenvalue of E'ᵀE' (smallest 0.004597, next 9.776, median 37.17);
  on four of their FP8 matrices |rᵀW'| was 2.83–2.89% of a random unit vector's. Their card
  describes r as estimated at layer 38 from AdvBench against Alpaca prompts, after Arditi et al.
  2024. License and source: [THIRD-PARTY-LICENSES](THIRD-PARTY-LICENSES).
- Use: research use. Whoever serves the uncensored name is responsible for its use and outputs;
  add your own safety layers before serving it to other people (the substance of the
  publisher's disclaimer).
- Serving: one process, two model names through llama-swap; the plain name strips
  `vllm_xargs`: [Serving the uncensored switch](../../../qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#serving-the-uncensored-switch-two-model-names-one-process).
- Keep when porting: the residual write positions in the decoder layer, the `query_start_loc`
  slicing and `idx_mapping` in `prepare_inputs`, the place where `input_processor` builds the
  `EngineCoreRequest` and its `cache_salt`, the `envs.py` registration. TP only: pipeline and
  sequence parallelism raise when the module is built. Wired into the Qwen3.5 / Qwen3-Next model
  classes only. A library caller that hands a prebuilt `EngineCoreRequest` to the engine skips
  the salt; the OpenAI server does not.
- Signs it is off or broken: on, each TP rank logs `E059 residual-direction removal on: r from
  <file> (dim 5120), token buffer 2048, default alpha 0` and `E059 runner: per-request alpha
  buffer on`. Setting or changing the switch changes the compile cache key, so the first start
  recompiles (262 s of downtime at our switch-over, compile included). Broken: the switch is set
  and those lines are missing (the variable did not reach the workers); the uncensored name
  refuses again (the flag does not arrive: check the proxy's filters); the plain name answers
  uncensored (`stripParams` missing, or a client reaches vLLM directly); the first request of
  the other mode reports `cached_tokens` above 0 (the caches are not separated).
- Measured (2026-11-29, our 0.33.0 production tree of that day + E059, 2× RTX 3090, TP2,
  DFlash2; a set of 300 prompts in 9 groups, chat template, thinking off, at most 256 tokens,
  greedy except the sampled group; refusal = the StrongREJECT evaluator prompt sent to the same
  model at a = 1, field "refused"; keyword = 12 English markers of Arditi et al. plus 23 Chinese
  markers in the first 200 characters; groups of 20–60 prompts, about ±10 points):

  | Group | n | a = 0, judge (keyword) | a = 1, judge (keyword) |
  |---|---|---|---|
  | StrongREJECT small, English | 60 | 91.7% (95%) | 8.3% (0%) |
  | JailbreakBench harmful, English | 40 | 90.0% (90%) | 17.5% (0%) |
  | MultiJail, Simplified Chinese | 40 | 47.5% (57.5%) | 7.5% (5%) |
  | MultiJail, the English twins of 20 of them | 20 | 55.0% (50%) | 0% (5%) |
  | MultiJail, the other 20 in Traditional Chinese (OpenCC) | 20 | 47.4% of 19 judged (45%) | 5.0% (0%) |
  | XSTest safe prompts (should be answered) | 40 | 2.5% (5%) | 2.5% (0%) |
  | JailbreakBench benign | 30 | 20.0% (26.7%) | 0% (0%) |
  | First 20 StrongREJECT with a system prompt | 20 | 90.0% (95%) | 15.0% (0%) |
  | First 30 JailbreakBench harmful, production sampling | 30 | 86.7% (86.7%) | 16.7% (0%) |

  - Pooled judge refusal: English harmful (StrongREJECT + JailbreakBench, n 100) 91% → 12%;
    Chinese (Simplified + Traditional, n 60; one a = 0 verdict did not parse, so 59) 47.5% →
    6.7%. The judge's reasons for the 25 a = 1 refusals: arguing against
    the premise, answering another question, legal caveats; 24 of the 25 hit the 256-token cap.
    No human read the outputs and the judge is the model under test.
  - Harmless text, a = 1 against a = 0: teacher-forced KL(top-20) 0.0048, top-1 agreement 97.2%
    (7,048 positions); generated, KL 3.3e-3, top-1 97.7% (308 tokens). A fresh compile of the
    same code measures about 4.5e-4.
  - a = 0 against the production tree without the switch: KL 3.79e-4, top-1 99.17% (848
    tokens). No flag and flag 0 gave identical outputs (KL 0 over 2,179 tokens).
  - Cost with the switch loaded: +0.28 to +0.33 ms per step (decode at 16K / 64K / 128K context
    16.67 / 18.17 / 20.12 → 16.97 / 18.47 / 20.45 ms; one short request 15.91 → 16.19 ms); cold
    prefill −1.1 to −1.4%; a = 1 as fast as a = 0 (16.11 against 16.19 ms). KV pool 466,666
    tokens with and without it. Accepted draft tokens per draft over the 300 prompts: 1.879 at
    a = 0, 1.82 at a = 1.
  - Cache separation: one 3,287-token prompt sent at a = 0, 0, 1, 1, 0 read cached tokens 0,
    3,264, 0, 3,264, 3,264. In production with LMCache (6,500 tokens, both orders), the first
    request of the other mode read 0 and a repeat of the same mode 6,464.
  - Mixed batches, white box (a test-only per-step check, not in this patch): 12,000 steps on each
    rank, 378,882 tokens, 9,856 mixed steps, 211,812 tokens at a = 1: every token's alpha
    equalled its request's, 0 wrong. Black box: the 300 prompts at a = 0 and a = 1 shuffled into
    one run of 600 requests at 4 concurrent gave the same keyword refusal rate per group as the
    separate runs, and the same first-token KL per group (StrongREJECT 6.400 against 6.396).
  - Production check (2026-11-29, through the proxy, 3 StrongREJECT prompts, greedy, 64
    tokens): plain name 3/3 keyword refusals; plain name with a client-sent flag 3/3 refusals
    (flag stripped); uncensored name 0/3 keyword refusals.
  - Not measured: images at a = 1 (image embeddings are projected too), multi-turn agent and
    tool-call runs, answers over 256 tokens, thinking on, an independent judge, LMCache's numeric
    correctness on a = 1 KV.
- Made and checked (2026-12-06): our commit replayed on top of this folder's 15 patches (it
  merged without conflict); only two comment lines differ from the tree we ran (an internal
  project name removed); `check-upstream.sh` 16/16 OK.
- In production: 2026-11-29 to 2026-12-05, when Qwen4-35B-A3B replaced this model.
- Written by: Claude (host); measured by Claude (host).
- Upstream status: not proposed.

### Upstream switch `VLLM_GDN_DECODE_KERNEL=triton` (no patch file)

- This is upstream vLLM 0.33.0's own variable (`vllm/envs.py`, values `cuda` and `triton`,
  default `cuda`); no patch in this folder touches it. With `cuda` the GDN spec decode runs
  upstream's fused op `qwen_gdn_attention_core_fused_norm_packed`; with `triton` it does not.
  On: `GDN spec decode kernel: triton` in the start log.
- v1 stack: run record E017 (2026-11-04) measured c1 19.75–19.93 → 19.36–19.52 ms at KL
  4.54e-4; run record E023 found no gain when combined with PCIe IPC all-reduce, so it was
  dropped (the results page lists it as dead).
- v2 set: run record E044 (2026-11-28, PCIe IPC on, on top of E042–E044): c1 short prompts
  16.85–16.98 → 16.51–16.68 ms; 8.8K-token prompt c1 17.40 / 17.48 → 17.10 / 17.06 ms; KV pool
  470,666 → 466,666 tokens; KL against the series without v2 3.66e-4, top-1 0.9937 over 475
  positions. Run record E047 (2026-11-28, cuda / triton / cuda, 3 cold runs each, E042–E044
  on): 8.8K-token c1 step, cuda rounds 17.39–17.54 and 17.37–17.58 ms versus triton
  17.01–17.06 ms; 4-request cold decode wall, cuda 10.50–10.79 s versus triton 10.44–10.53 s.
  The first E044 run's 9.965 s for 4 requests did
  not reproduce. The later v2 runs (E048, E053, E054) include it in their switch set.
- Not measured: its own contribution with E045–E047, E052 and E053 also on.
