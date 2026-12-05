# Qwen4-35B-A3B on 2× RTX 3090

vLLM and LMCache patches for **Qwen4-35B-A3B**—a mixture-of-experts model with Gated DeltaNet (GDN), QSA sparse-attention layers, a per-layer n-gram embedding table (PLE), and a one-layer MTP head—served with MTP speculative decoding. Live in our production since **2026-12-05 07:47**, replacing Qwen3.8-27B.

Agents start at [`AGENTS.md`](../AGENTS.md). All experiments and measured tables live in [`results/README.md`](results/README.md).

---

## Scope: one model, one rig

- **Model:** Qwen4-35B-A3B — 40 layers (`10 × (3 GDN + 1 QSA)`), 256 routed experts (8 routed + 1 shared active per token), 10M-row PLE n-gram table, 1 MTP layer.
  - Checkpoint: [`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) — routed experts INT4 (`compressed-tensors`, group 32), PLE table FP8 (20.48 GB), everything else BF16.
- **Machine:** 2× RTX 3090 (`sm_86`), tensor parallel 2 over PCIe (no NVLink); PLE table read from an NVMe SSD.

Why these patches exist for this setup:

- **BF16 dense layers dominate at 1 request** because only routed experts are 4-bit → `E067`, `E071`.
- **256 small experts at M ≤ 32** turn upstream MoE into a chain of tiny launches → `E070`, `E074`, `E081` (tuned for `sm_86` and its 82 SMs).
- **20.48 GB PLE table does not fit in 2 × 24 GB VRAM** beside weights and KV → read rows from NVMe off the critical path every step (`E066`, `E072`, `E080`).
- **No vLLM release included Qwen4 on 2026-12-04** → targets PR #71659 head `23ead69` (`E065a`).

We test no other model, GPU, quantization, or parallel size, and we do not support them. To adapt this to another machine, use [`skills/port-to-your-hardware`](../skills/port-to-your-hardware/SKILL.md).

---

## Index

| Engine | Folder | Patches | Status |
|---|---|---|---|
| **vLLM PR #71659**<br>*(head 23ead69)* | [`vllm/pr71659-23ead69`](vllm/pr71659-23ead69/README.md) | • Bring-up: E065a, E065b<br>• Ported: E006a/b/c, E043–E047, E058<br>• New: E066–E075, E077, E080, E081, E083, E084 *(25 patches)* | Production<br>*(since 2026-12-05)* |
| **LMCache 0.5.6** | [`lmcache/v0.5.6`](lmcache/v0.5.6/README.md) | • 27B set: E014, E030, E033, E034, E062<br>• New: E041, E078, E084, E085 *(9 patches)* | Production<br>*(since 2026-12-05)* |

### Summary of measured results (2026-12-05)

| Metric | Result | Details |
|---|---|---|
| **Aggregate tok/s**<br>*(1 / 2 / 4 / 8 req)* | **282.0 / 457.8 /<br>741.4 / 1,130.3** | • vs unpatched PR tree, MTP off: 125.1 / 222.3 / 387.1 / 630.7 *(2.25×–1.79×)*<br>• vs third-party no-NVLink, MTP 1: 173.1 / 293.1 / 523.7 / 779.4 *(1.63×–1.45×)*<br>• One run per level |
| **Decode step**<br>*(1 req, MTP 2)* | **7.49 ms** | 290.2 tok/s per stream, 1.17 accepted draft tokens/step |
| **KV pool** | **597,328 tokens** | BF16 KV at 262,144-token context limit |
| **Short agent turn TTFT**<br>*(128K cached)* | **62–73 ms** | Down from 121–295 ms |
| **Concurrent LMCache restores** | **0 / 36 failed** | Down from 2 / 36 before E085 |

Full breakdowns and raw-file basis: [`results/README.md`](results/README.md).

---

## Test rig

### Hardware & software stack

| Component | Configuration |
|---|---|
| **GPUs** | 2× RTX 3090 (sm_86), TP2 over PCIe (no NVLink)<br>Same machine and GPU settings as [Qwen3.8-27B test rig](../qwen3.8-27b/README.md#test-rig) |
| **CPU / RAM** | Ryzen 9 5900X, 125 GB |
| **Storage** | PLE table files on a separate PCIe 4.0 NVMe SSD;<br>rest of checkpoint on another NVMe |
| **Engine stack** | vLLM PR #71659 tree on the merge base's precompiled library<br>PyTorch 2.14.0+cu132, FlashInfer 0.7.6 |
| **KV connector** | LMCacheMPConnector (kv_both, kv_load_failure_policy: recompute) |
| **LMCache L2** | nixl_store_dynamic (POSIX, direct I/O)<br>Production L1 48 GB *(measurements used a 40 GB test server)* |

### Production flags

**vLLM server flags** (BF16 KV):

```bash
--tensor-parallel-size 2 \
--max-model-len 262144 \
--gpu-memory-utilization 0.92 \
--max-num-seqs 8 \
--max-num-batched-tokens 4352 \
--engram-config.disk_offload true \
--prefix-match-unit 64 \
--prefix-cache-retention-interval 4352 \
--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4","use_local_argmax_reduction":true}' \
--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,128,256,512]}' \
--reasoning-parser qwen4 \
--tool-call-parser qwen4 \
--enable-auto-tool-choice
```

**LMCache server flags:**

```bash
--chunk-size 1088 \
--separate-object-groups \
--l1-size-gb 48 \
--l2-store-policy default
```

### Production environment switches

**vLLM process:**

```bash
# PCIe all-reduce
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
NCCL_P2P_DISABLE=0
NCCL_P2P_LEVEL=PXB
NCCL_CUMEM_ENABLE=0

# Async NVMe PLE read + step overlap
VLLM_MEOW_PLE_ASYNC=1
VLLM_MEOW_PLE_THREADS=32
VLLM_MEOW_PLE_OVERLAP=1
VLLM_MEOW_PLE_STATS=50                     # log only

# Kernels & CUDA-graph host overhead
VLLM_MEOW_GFULL=1
VLLM_MEOW_DENSE_GEMM=1
VLLM_MEOW_DENSE_EPI=1
VLLM_MEOW_MOE_FUSED=32
VLLM_MEOW_MOE_FUSED_V2=1
VLLM_MEOW_MOE_FUSED_V3=1
VLLM_MEOW_MOE_FUSED_CACHE=<cache-dir>
VLLM_MEOW_TP_SAMPLE_BCAST=1
VLLM_FAST_TEXT_EMBEDS=1
VLLM_GDN_SHORT_PREFILL_MAX=256

# Qwen4 parsers, short turns, and LMCache integration
VLLM_MEOW_QWEN4_THINK=1
VLLM_MEOW_QWEN4_PREFILL=1
VLLM_MEOW_TURN=steplog,inblock,tokmemo,lmcgate
VLLM_MEOW_KV_EVICT_STORED=1
VLLM_MEOW_KV_B4=1
LMCACHE_MEOW_EVICT_STORED=1
LMCACHE_MEOW_LOCAL_SKIP=1
LMCACHE_MEOW_LOOKUP_WAIT_MS=5
LMCACHE_MEOW_CKPT_K=4
```

**LMCache server process:**

```bash
LMCACHE_MEOW_RETRIEVE_RELOCK=1
LMCACHE_MEOW_L2_SYNC=1
LMCACHE_MEOW_LOCAL_SKIP=1
LMCACHE_MEOW_RESERVE_FALLBACK=1
LMCACHE_MEOW_SYNC_EVICT=1
```

> Our production engine also carries unpublished changes; none of them was switched on in the measurements on the results page. Measurements are single runs or two interleaved runs per arm on this rig under the dates given; same-config runs differ by up to about ±5% per level.

---

## Checked on 2026-12-05

- **vLLM:** 25-patch series applies with zero fuzz to a clean checkout of `23ead69` and to GitHub's files at that commit (`check-upstream.sh`: 25/25 OK). The result equals our candidate tree in all 61 modified files under `vllm/`, apart from one unpublished experiment and comment-only rewrites ([details](vllm/pr71659-23ead69/README.md)).
- **LMCache:** 9-patch series applies with zero fuzz to `v0.5.6` (`check-upstream.sh`: 9/9 OK) and equals our candidate tree apart from three comment lines.
- **Production match:** the candidate trees are the ones our production engine was frozen from on 2026-12-05.
- **Not checked:** a source build of the vLLM tree; `kv_probe` (the 27B KV checksum test) on this model.
