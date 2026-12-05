# Qwen4-35B-A3B on 2× RTX 3090

vLLM and LMCache patches for Qwen4-35B-A3B, a mixture-of-experts model with Gated DeltaNet (GDN)
and QSA sparse-attention layers, a per-layer n-gram embedding table (PLE) and a one-layer MTP
head, served with MTP speculative decoding. In our production since 2026-12-05 07:47, where it
replaced the Qwen3.8-27B.

Agents start at [AGENTS.md](../AGENTS.md). Every experiment behind these patches and the measured
tables: [results](results/README.md).

## Scope: one model, one rig

- Model: Qwen4-35B-A3B, 40 layers = 10 × (3 GDN + 1 QSA), 256 experts with 8 routed + 1 shared
  per token, n-gram table of 10M rows, 1 MTP layer. Checkpoint
  [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE):
  routed experts INT4 (compressed-tensors, group 32), PLE table FP8 (20.48 GB), everything else
  BF16.
- Machine: 2× RTX 3090 (sm86), tensor parallel 2 over PCIe, no NVLink; the PLE table read from an
  NVMe SSD.

The design choices follow from that setup:

- Only the routed experts are 4-bit, so the BF16 dense layers dominate a decode step at one
  request (E067, E071).
- 256 small experts at M ≤ 32 make the upstream MoE path a chain of small launches (E070, E074,
  E081); the kernels are built for sm_86 and its 82 SMs.
- The 20.48 GB PLE table does not fit next to the weights in 2 × 24 GB, so its rows are read from
  disk every step (E066, E072, E080).
- No vLLM release contained Qwen4 on 2026-12-04, so the vLLM set targets the PR head (E065a).

We test no other model, GPU, quantization or parallel size, and we do not support them. To port,
use the [port skill](../skills/port-to-your-hardware/SKILL.md).

## Index

| Engine | Folder | Patches | Tested |
|---|---|---|---|
| vLLM PR #71659, head 23ead69 | [`vllm/pr71659-23ead69`](vllm/pr71659-23ead69/README.md) | E065a, E065b; ports E006a/b/c, E043–E047, E058; new E066–E075, E077, E080, E081, E083, E084 (25 patches) | in our production since 2026-12-05 |
| LMCache 0.5.6 | [`lmcache/v0.5.6`](lmcache/v0.5.6/README.md) | the Qwen3.8-27B set (E014, E030, E033, E034, E062) + E041, E078, E084, E085 | in our production since 2026-12-05 |

What it measured (2026-12-05, details and raw-file basis in [results](results/README.md)):

- Aggregate tok/s at 1 / 2 / 4 / 8 requests: unpatched PR tree with MTP off 125.1 / 222.3 /
  387.1 / 630.7; third-party settings for a pair without NVLink (MTP 1) 173.1 / 293.1 / 523.7 /
  779.4; our full set 282.0 / 457.8 / 741.4 / 1,130.3 (2.25× to 1.79× the first, 1.63× to 1.45×
  the second). One run per level.
- Decode step at one request with MTP 2: 7.49 ms (per-stream 290.2 tok/s, 1.17 accepted draft
  tokens per step). KV pool 597,328 tokens at a 262,144-token context limit.
- Short agent turns on a 128K cached history: 62–73 ms to first token (from 121–295 ms).
- Concurrent restores from LMCache: 2 of 36 failed before E085, 0 of 36 after.

## Test rig

| | |
|---|---|
| GPUs | 2× RTX 3090 (sm86), TP2 over PCIe (no NVLink), the same machine and GPU settings as the [Qwen3.8-27B test rig](../qwen3.8-27b/README.md#test-rig) |
| CPU, RAM | Ryzen 9 5900X, 125 GB |
| Disk | PLE table files on a separate PCIe 4.0 NVMe SSD, the rest of the checkpoint on another NVMe |
| Stack | vLLM PR #71659 tree on the precompiled library of its merge base, torch 2.14.0+cu132, FlashInfer 0.7.6 |
| Speculative | `--speculative-config '{"method":"mtp","num_speculative_tokens":2,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4","use_local_argmax_reduction":true}'` |
| vLLM flags | `--tensor-parallel-size 2 --max-model-len 262144 --gpu-memory-utilization 0.92 --max-num-seqs 8 --max-num-batched-tokens 4352 --engram-config.disk_offload true --prefix-match-unit 64 --prefix-cache-retention-interval 4352 --compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,128,256,512]}' --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice`; BF16 KV |
| All-reduce | `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`, `NCCL_P2P_DISABLE=0`, `NCCL_P2P_LEVEL=PXB`, `NCCL_CUMEM_ENABLE=0` |
| KV connector | `LMCacheMPConnector`, `kv_both`, `kv_load_failure_policy: recompute` |
| LMCache server | `--chunk-size 1088 --separate-object-groups --l1-size-gb 48 --l2-store-policy default`, L2 `nixl_store_dynamic` (POSIX, direct I/O); measurements used a test server with L1 40 GB |

Production switches (vLLM process): `VLLM_MEOW_PLE_ASYNC=1 VLLM_MEOW_PLE_THREADS=32
VLLM_MEOW_PLE_OVERLAP=1 VLLM_MEOW_GFULL=1 VLLM_MEOW_DENSE_GEMM=1 VLLM_MEOW_DENSE_EPI=1
VLLM_MEOW_MOE_FUSED=32 VLLM_MEOW_MOE_FUSED_V2=1 VLLM_MEOW_MOE_FUSED_V3=1 VLLM_MEOW_TP_SAMPLE_BCAST=1
VLLM_FAST_TEXT_EMBEDS=1 VLLM_GDN_SHORT_PREFILL_MAX=256 VLLM_MEOW_QWEN4_THINK=1
VLLM_MEOW_QWEN4_PREFILL=1 VLLM_MEOW_TURN=steplog,inblock,tokmemo,lmcgate VLLM_MEOW_KV_EVICT_STORED=1
VLLM_MEOW_KV_B4=1 LMCACHE_MEOW_EVICT_STORED=1 LMCACHE_MEOW_LOCAL_SKIP=1 LMCACHE_MEOW_LOOKUP_WAIT_MS=5
LMCACHE_MEOW_CKPT_K=4`, plus `VLLM_MEOW_PLE_STATS=50` (log only) and `VLLM_MEOW_MOE_FUSED_CACHE`.
LMCache server: `LMCACHE_MEOW_RETRIEVE_RELOCK=1 LMCACHE_MEOW_L2_SYNC=1 LMCACHE_MEOW_LOCAL_SKIP=1
LMCACHE_MEOW_RESERVE_FALLBACK=1 LMCACHE_MEOW_SYNC_EVICT=1`. Our production engine also carries
changes we do not publish; none of them is switched on in the measurements on the results page.

Measurements are single runs or two interleaved runs per arm on this one rig, under the dates
given. Same-config runs differ by up to about ±5% per level.

## Checked on 2026-12-05

- vLLM: the 25-patch series applies with zero fuzz to a clean checkout of 23ead69 and to the
  files GitHub serves at that commit (`check-upstream.sh`: 25 of 25 OK). The result equals our
  candidate tree in all 61 files it changes under `vllm/`, apart from one unpublished experiment
  and comment-only rewrites; details on the [version page](vllm/pr71659-23ead69/README.md).
- LMCache: the 9-patch series applies with zero fuzz to the v0.5.6 tag (`check-upstream.sh`: 9 of
  9 OK); the result equals our candidate tree apart from three comment lines.
- The candidate trees are the ones our production engine was frozen from on 2026-12-05.
- Not checked: a source build of the vLLM tree; kv_probe (the 27B KV checksum test) on this model.
