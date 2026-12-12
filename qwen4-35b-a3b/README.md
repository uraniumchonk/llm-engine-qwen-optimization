# Qwen4-35B-A3B on 2× RTX 3090

vLLM and LMCache patches for **Qwen4-35B-A3B** (MoE with Gated DeltaNet, QSA sparse attention, a per-layer n-gram PLE table, and a 1-layer MTP head) served with MTP speculative decoding. Live in production since **2026-12-05 07:47** (replacing Qwen3.8-27B); current **v2.3** stack since **2026-12-13 00:28**: v2.2 (12-12 10:20; v2.1 + two engine-exit fixes) plus patch 49: a computed prompt no longer holds about twice its KV blocks (not timed). v2.1 was v2 (patches 28–43, from 2026-12-11 09:51) plus patches 44–46 and LMCache L1 24 GiB. A first v2 run on 2026-12-11 (06:05 to 07:54) was rolled back after broken replies: the two builds read each other's cached state from one LMCache store, not a fault of v2's decoding ([details](results/README.md#v2-against-v1-2026-12-11-one-window)); the store is now emptied at every switch between builds.

Agents start at [`AGENTS.md`](../AGENTS.md) · All experiments and measured tables: [`results/README.md`](results/README.md)

[Scope](#scope-one-model-one-rig) · [Index & results](#index) · [Test rig](#test-rig) · [Production flags](#production-flags) · [Switches](#production-environment-switches) · [Before you change](#before-you-change-these-for-your-machine) · [Checks](#checked-on-2026-12-13-v23)

---

## Scope: one model, one rig

- **Model:** Qwen4-35B-A3B — 40 layers (`10 × (3 GDN + 1 QSA)`), 256 routed experts (8 routed + 1 shared active per token), 10M-row PLE n-gram table, 1 MTP layer.
  - **Base checkpoint:** [`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) — routed experts INT4 (`compressed-tensors`, group 32), PLE table FP8 (20.48 GB), everything else BF16.
  - **Production model folder (since 2026-12-07; v1, v2, v2.1, v2.2 and v2.3):** base checkpoint plus two changes:
    1. MTP layer replaced by Qwen's 2026-12-07 update ([`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), *"Update MTP weights (1207)"*; MTP experts quantized INT4 group 32, other MTP tensors BF16; main weights unchanged).
    2. `zh_hant` component of [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) v2.0 merged into `lm_head` at scale 1.0 (reduces Simplified-Chinese tokens in Traditional-Chinese replies).
    *(2026-12-05 numbers below use the published checkpoint; v1/v2 numbers use the production folder.)*
- **Machine:** 2× RTX 3090 (`sm_86`), TP2 over PCIe with peer-to-peer on (no NVLink bridge: PCIe switch + NVIDIA open kernel modules with the GeForce P2P patch, [`hardware/pcie-p2p.md`](../hardware/pcie-p2p.md)); PLE table read from an NVMe SSD.

Why these patches exist for this setup:

- **BF16 dense layers dominate at 1 request** because only routed experts are 4-bit → `E067`, `E071`.
- **256 small experts at M ≤ 32** turn upstream MoE into a chain of tiny launches → `E070`, `E074`, `E081`, `E100` (tuned for `sm_86` and its 82 SMs).
- **20.48 GB PLE table does not fit in 2 × 24 GB VRAM** beside weights and KV → read rows from NVMe off the critical path every step (`E066`, `E072`, `E080`).
- **No vLLM release included Qwen4 on 2026-12-04** → targets PR #71659 head `23ead69` (`E065a`).

We test no other model, GPU, quantization, or parallel size, and we do not support them. To adapt this to another machine, use [`skills/port-to-your-hardware`](../skills/port-to-your-hardware/SKILL.md).

---

## Index

| Engine | Folder | Patches | Status |
|---|---|---|---|
| **vLLM PR #71659**<br>*(head 23ead69)* | [vllm/pr71659&#8209;23ead69](vllm/pr71659-23ead69/README.md) | **49 patches total:**<br>• Bring-up: E065a, E065b<br>• Ported: E006a/b/c, E043–E047, E058<br>• New (12&#8209;05): E066–E075, E077, E080–E084<br>• Fix (12&#8209;05): E091 *(not in prod build)*<br>• Uncensored (12&#8209;06): E059<br>• v2 (12&#8209;11): E100, E105a–n, E106 *(tools off)*<br>• v2.1 (12&#8209;12): E106, E106c<br>• v2.2 (12&#8209;12): E106f, E106g<br>• v2.3 (12&#8209;13): E106h | Production<br>*(since 2026&#8209;12&#8209;05;<br>v2.3 since 2026&#8209;12&#8209;13)* |
| **LMCache 0.5.6** | [lmcache/v0.5.6](lmcache/v0.5.6/README.md) | **9 patches total:**<br>• 27B set: E014, E030, E033, E034, E062<br>• New: E041, E078, E084, E085 | Production<br>*(since 2026&#8209;12&#8209;05)* |

### v2.1 against v2 (2026-12-12, one session)

v2.1 = v2 + patches 44–46 ([cards](vllm/pr71659-23ead69/README.md#cards-v21-patches-4446-in-production-since-2026-12-12)). Both trees in one test session with their production flags, sampled replay of 81 of our agent requests (not published); change paired by request with its 95% interval:

| Metric | v2 | v2.1 |
|---|---:|---:|
| **Decode tok/s, 1 req** | 399.4 | **408.2** *(+2.2%; −0.4 to +4.9)* |
| **Per-stream decode tok/s, 4 req** | 217.5 | **225.8** *(+3.8%; +1.6 to +6.1)* |

The 1-request interval includes zero; decode step 8.110 → 8.068 ms (−0.5%; −0.8 to −0.2), aggregate at 4 requests 676.8 → 689.8 tok/s (+1.9%, one pass each), 0 errors in 81 requests in each pass ([results](results/README.md#v21-against-v2-2026-12-12-one-session)).

v2.2 (2026-12-12 10:20 to 2026-12-13 00:27) = v2.1 + patches 47–48, two engine-exit fixes ([cards](vllm/pr71659-23ead69/README.md#cards-v22-patches-4748-in-production-since-2026-12-12)); they act only where v2.1 ended the engine. v2.3, live since 2026-12-13 00:28, = v2.2 + patch 49 ([card](vllm/pr71659-23ead69/README.md#cards-v23-patch-49-in-production-since-2026-12-13)): a request that computes its prompt holds about its prompt's KV blocks plus a fixed number instead of about twice its prompt's blocks. Neither was timed.

### v2 against v1 (2026-12-11, one window)

- **v1** (previous build, 2026-12-05 to 12-11): 27 patches, MTP 3 greedy drafts at 1–2 requests and 2 from 3 up.
- **v2** (live 2026-12-11 09:51 to 2026-12-12 06:18, then v2.1): 43 patches, MTP 4 probabilistic drafts at 1–2 requests and 2 from 3 up, block verification.
- Each arm ran on its own freshly emptied test LMCache, so no measured run restored the other build's state (the cause of the first run's broken replies, status above).
- Same production model folder, one window, no unpublished code switched on, one run per version. Details: [`results/README.md`](results/README.md#v2-against-v1-2026-12-11-one-window).

| Metric | v1 | v2 |
|---|---:|---:|
| **Decode tok/s, sampled replay**<br>*(1 req, 41 agent requests, not published)* | 339.7 | **387.9** *(+14.2%)* |
| **Decode step**<br>*(same replay)* | 8.56&nbsp;ms | **8.24&nbsp;ms** |
| **Accepted draft tokens / step**<br>*(same replay)* | 1.919 | **2.211** |
| **Aggregate tok/s at temperature 0**<br>*(six bench prompts, 1 / 2 / 4 / 8 req)* | 322.3 / 488.5<br>781.1 / 1,171.2 | 340.1 / 481.0<br>817.5 / 1,171.2 |
| **KV pool**<br>*(production engine, 262,144 max context)* | 584,403 tokens | 561,182 tokens *(v2.1 the same;<br>v2.2 and v2.3 562,153)* |

The sampled replay and `typev2` suite (results page) are the v2-vs-v1 comparison; the temperature-0 sweep repeats the 2026-12-05 method and undersells v2, whose probabilistic drafts lose ~10% on temperature-0 requests ([E105g card](vllm/pr71659-23ead69/README.md#e105g-probabilistic-mtp-drafts-cut-to-the-requests-top-k--top-p-in-two-kernels)).

### Summary of measured results (2026-12-05)

| Metric | Result | Details |
|---|---|---|
| **Aggregate tok/s**<br>*(1 / 2 / 4 / 8 req)* | **282.0&nbsp;/&nbsp;457.8**<br>**741.4&nbsp;/&nbsp;1,130.3** | • vs unpatched PR tree, MTP off: 125.1 / 222.3 / 387.1 / 630.7 *(2.25×–1.79×)*<br>• vs third-party no-NVLink, MTP 1: 173.1 / 293.1 / 523.7 / 779.4 *(1.63×–1.45×)*<br>• One run per level |
| **Decode step**<br>*(1 req, MTP 2)* | **7.49&nbsp;ms** | 290.2 tok/s per stream, 1.17 accepted draft tokens/step |
| **KV pool** | **597,328&nbsp;tokens** | BF16 KV at 262,144-token context limit |
| **Short agent turn TTFT**<br>*(128K cached)* | **62–73&nbsp;ms** | Down from 121–295&nbsp;ms |
| **Concurrent LMCache restores** | **0 / 36 failed** | Down from 2 / 36 before E085 |

Full breakdowns and raw-file basis: [`results/README.md`](results/README.md).

---

## Test rig

### Hardware & software stack

| Component | Configuration |
|---|---|
| **GPUs** | 2× RTX 3090 (sm_86), TP2 over PCIe, no NVLink bridge<br>Same machine and GPU settings as [Qwen3.8-27B test rig](../qwen3.8-27b/README.md#test-rig) |
| **GPU interconnect** | Both cards in x16 slots of a PCIe Gen4 switch (Broadcom PEX88096), nvidia-smi topo PXB;<br>P2P OK, ~26 GB/s per direction. Driver 610.43.02, NVIDIA open kernel modules + GeForce P2P patch ([hardware/pcie-p2p.md](../hardware/pcie-p2p.md)) |
| **CPU / RAM** | Ryzen 9 5900X, 125 GB |
| **Storage** | PLE table files on a separate PCIe 4.0 NVMe SSD;<br>rest of checkpoint on another NVMe |
| **Engine stack** | vLLM PR #71659 tree on the merge base's precompiled library<br>PyTorch 2.14.0+cu132, FlashInfer 0.7.6, Python 3.12.3<br>CUDA 13 toolkit for JIT builds from NVIDIA pip wheels (nvidia-cuda-nvcc, nvidia-cuda-runtime 13.2 under nvidia/cu13) |
| **KV connector** | LMCacheMPConnector (kv_both, kv_load_failure_policy: recompute) |
| **LMCache L2** | nixl_store_dynamic (POSIX, direct I/O)<br>Production L1 24&nbsp;GiB since 2026-12-12 (48 before): a full KV pool is 12.5&nbsp;GiB<br>of cached attention objects; a key read back from NVMe costs a median 2.4&nbsp;ms<br>*(12-05 measurements used a 40&nbsp;GB test server)* |

### Production flags

**vLLM server flags** (BF16 KV):

```bash
--tensor-parallel-size 2 \
--max-model-len 262144 \
--gpu-memory-utilization 0.906 \
--max-num-seqs 8 \
--max-num-batched-tokens 4352 \
--engram-config.disk_offload true \
--prefix-match-unit 64 \
--prefix-cache-retention-interval 4352 \
--speculative-config '{"method":"mtp","num_speculative_tokens":4,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4","num_speculative_tokens_per_batch_size":[[1,2,4],[3,512,2]],"draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,128,256,512]}' \
--reasoning-parser qwen4 \
--tool-call-parser qwen4 \
--enable-auto-tool-choice
```

- **Speculative config history:** the command above is v2's, unchanged in v2.1, v2.2 and v2.3 (live since 2026-12-13 00:28): 4 drafts at 1–2 requests, 2 from 3 up, probabilistic drafts with block verification (E105g). v1 (2026-12-07 to 12-11) ran `num_speculative_tokens: 3`, schedule `[[1,2,3],[3,512,2]]`, `use_local_argmax_reduction: true`; the 2026-12-05 stack ran `num_speculative_tokens: 2` with local argmax.

**LMCache server flags:**

```bash
--chunk-size 1088 \
--separate-object-groups \
--l1-size-gb 24 \
--l2-store-policy default
```

### Production environment switches

**vLLM process:**

```bash
# PCIe all-reduce (needs P2P between the cards: nvidia-smi topo -p2p r)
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
VLLM_MEOW_KV_B4_K=4                             # E106h (v2.3, 2026-12-13): = LMCACHE_MEOW_CKPT_K below
VLLM_MEOW_KV_B4_FREE=1                          # E106h (v2.3): acts only with LMCACHE_MEOW_OFFER_PIN=1 (tree notes)
LMCACHE_MEOW_EVICT_STORED=1
LMCACHE_MEOW_LOCAL_SKIP=1
LMCACHE_MEOW_LOOKUP_WAIT_MS=5
LMCACHE_MEOW_CKPT_K=4

# Uncensored switch (E059 card): loaded for all requests; only the second model name sends a = 1.5
VLLM_MEOW_ABL_VEC=<vllm/pr71659-23ead69/directions/heretic-ablation.safetensors>

# v2 (2026-12-11): drafting, exact target head, communication, MoE build, GDN verify kernel
VLLM_MEOW_DRAFT_VOCAB=<your token list .json>   # E105c (ours is not published; card)
VLLM_MEOW_DRAFT_TRUNC=1                         # E105g
VLLM_MEOW_DRAFT_FASTPROB=2                      # E105g
VLLM_MEOW_DRAFT_TOPK=1                          # E105g
VLLM_MEOW_DRAFT_TRUNC_KMAX=32                   # E105g
VLLM_MEOW_EXACT_HEAD=1                          # E105h
VLLM_MEOW_MTP_FC_REPL=1                         # E105i
VLLM_MEOW_IPC_AG=1                              # E105k
VLLM_MEOW_AR_COMBINE=1                          # E105n
VLLM_MEOW_GDN_SPLIT=1                           # E105f (build ext/meow_gdn_split first)
VLLM_MEOW_MOE_FUSED_V4=32                       # E100
# E106 is on by default (VLLM_MEOW_COW_GUARD=0 turns it off)

# v2.1 (2026-12-12): draft-head correction; E106c is on by default on sm_86 (VLLM_MEOW_QSA_SM86=0 turns it off)
VLLM_MEOW_HEAD_FIX=<your fitted .pt>            # E106 head fix (ours is not published; card)
VLLM_MEOW_HEAD_FIX_MODE=fold                    # E106 head fix

# 2026-12-12 07:46: QSA prefill workspace (upstream, default 512), with utilization 0.906
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128

# v2.2 (2026-12-12 10:20): no new switch. E106f is on by default (VLLM_MEOW_QSA_WS_GUARD=0 turns it off);
# E106g runs because VLLM_MEOW_TURN above contains inblock
```

**LMCache server process:**

```bash
LMCACHE_MEOW_RETRIEVE_RELOCK=1
LMCACHE_MEOW_L2_SYNC=1
LMCACHE_MEOW_LOCAL_SKIP=1
LMCACHE_MEOW_RESERVE_FALLBACK=1
LMCACHE_MEOW_SYNC_EVICT=1
```

> **Production tree notes:**
> - **v2.3 tree layout (2026-12-13):** the 49 patches minus E091 (our venv already has the `libcudart.so` link) plus unpublished E079 code below and our fitted head-fix file (not published). The live vLLM process also sets two switches from a 2026-12-08 LMCache change not yet in this repo (`LMCACHE_MEOW_OFFER_PIN=1`, `LMCACHE_MEOW_HIT_OFFER=1`); E106h's `VLLM_MEOW_KV_B4_FREE=1` acts only with the first; in the v1/v2 window both versions used the same test LMCache pair.
> - **Unpublished research code (E079):** direction files with several candidate sets, activation capture, norm-preserving and rank-k projection rows—kept off in all results-page measurements. Production serves the uncensored name in E059's mode (one set, rank 1); the E059 card names the tree behind each of its numbers.
> - **Run spread:** measurements are single runs or two interleaved runs per arm on this rig under the dates given; same-config runs differ by up to about ±5% per level.

### Before you change these for your machine

What we measured on this rig for the settings readers change first (2026-12-04 to 12-12):

- **P2P and the PCIe all-reduce:** These cards have no NVLink bridge and run P2P over a PCIe switch. On the PR tree without our patches (MTP 1, one run per level), FlashInfer PCIe IPC all-reduce beat `NCCL_P2P_DISABLE=1` + `--disable-custom-all-reduce` by 10–15% at 1 req and 12.5–30.7% at 4/6/12/16/24 req (54.6% at 8, where P2P-off dipped below its 6-req level). Run `nvidia-smi topo -p2p r` before disabling either; setup: [`hardware/pcie-p2p.md`](../hardware/pcie-p2p.md).
- **KV cache dtype:** FP8 KV grew the pool from 343,188 to 563,055 tokens but ran 5.6–8.8% slower at 1–8 requests ([results](results/README.md#speed-against-the-baselines-2026-12-05-one-window-one-run-per-level)); we run BF16 KV.
- **QSA prefill workspace on 24 GB cards:** a 512 MiB one-block request in every prefill call ended the engine when 317–358 MiB were free; since 2026-12-12 we run `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128` with utilization 0.906.
  - *Failure:* each prefill call of a QSA layer asks for the indexer's logits budget (512 MiB by default) as one block. At utilization 0.92 that request failed once in production (2026-12-06, a prompt near the context limit) and in nine test runs.
  - *Why both settings:* the start-up memory profile touches the same budget, so 128 MiB alone hands the space to the KV pool (561,182 → 587,396 tokens at 0.92). With 0.906 the pool stays at 561,182 tokens, the room outside it is what it was, and the block asked for is a quarter of the size; the failing case then ran 10 of 10 times.
  - *Cost:* prefill of a 254K-token prompt 9,518 / 9,445 / 9,414 → 9,353 / 9,346 / 9,341 tok/s (three runs each, −1.2%); a 16K prompt 10,782 vs 10,770 tok/s.
  - *Guard (v2.2, patch 47):* when even the configured budget does not fit, E106f halves it instead of ending the engine; at the 512 MiB default and utilization 0.92 the failing case ran 10 of 10 times with it ([E106f card](vllm/pr71659-23ead69/README.md#e106f-halve-the-qsa-prefill-logits-workspace-when-it-does-not-fit)).
- **Preemption with `inblock`:** on patches up to 46, a request preempted after it produced output could end the engine when it resumed (four exits in production on 2026-12-12, the first preemptions since v2 went live). Apply patch 48 or leave `inblock` out of `VLLM_MEOW_TURN` ([E106g card](vllm/pr71659-23ead69/README.md#e106g-a-running-requests-chunk-never-takes-the-inblock-checkpoint-column)).
  - *Why the pool filled that morning:* on patches up to 48 with B4, a computed prompt holds about twice its prompt's KV blocks, so an admission layer that budgets the KV pool by prompt tokens under-counts cold prompts by about 2× ([field notes](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/blob/main/FIELD_NOTES.md#11d-qwen4-35b-a3b-v22-cold-prompts-preemption-and-an-engine-exit-2026-12-12)).
  - *Since v2.3 (patch 49):* `VLLM_MEOW_KV_B4_K` and `VLLM_MEOW_KV_B4_FREE` give those blocks back; a computed 92-block prompt held 118 blocks instead of 210 on a test engine ([E106h card](vllm/pr71659-23ead69/README.md#e106h-b4-side-blocks-only-where-the-connector-stores-them-returned-when-stored)). Set `VLLM_MEOW_KV_B4_K` to the connector's `LMCACHE_MEOW_CKPT_K`.
- **MTP depth:**
  - *Original weights (2026-12-04, PR tree + E045–E047/E058/E066, one run/level):* MTP 3 ran 224.99 / 350.15 / 611.56 / 852.87 tok/s vs MTP 2's 232.18 / 372.75 / 635.00 / 1,001.93 at 1/2/4/8 req. Depths 5–8 hit an upstream assert on the QSA draft-token ring (vLLM #54552, fix PR #54912, open on 2026-12-05).
  - *Qwen 12-07 MTP weights (v1 → v2):* v1 ran 3 drafts at 1–2 req / 2 from 3 up; v2 runs 4 and 2 with probabilistic drafts. At 2 req with probabilistic drafts, 4 drafts were no faster than 3 (2026-12-10 sampled replay, two interleaved runs: aggregate 285.8 / 274.5 tok/s with 3 drafts vs 279.2 / 270.1 with 4); v2 keeps 4 at 2 req. Temperature-0 requests lose ~10% with probabilistic drafts (E105g card).
- **`--prefix-cache-retention-interval`:** vLLM requires a multiple of the scheduler block size and prints both numbers when mismatched. Here vLLM sets the attention block to 1,088 tokens (BF16 KV) or 2,176 (FP8 KV); `4352` is a multiple of both.
- **PLE table on NVMe or in RAM:** On this rig (12-core Ryzen 9 5900X, WD SN850X), NVMe with E066 + E072 matched pinned host RAM within the run spread ([results](results/README.md#ple-table-on-nvme-vs-in-ram-2026-12-05-two-runs-per-arm)). The reader uses buffered `pread` through the OS page cache, and `VLLM_MEOW_PLE_THREADS` counts threads per TP rank (32 × 2 = 64 here). Untested: fewer CPU cores, other SSDs, or a host short of free RAM. A reader on an 8-core CPU reported pinned RAM 13–22% faster than NVMe at 1–4 req (Reddit comment, 2026-12-05; GPU, SSD, and switch settings not stated).
- **Python and LMCache:** LMCache 0.5.6 declares `requires-python = ">=3.10,<3.14"` (0.5.7 is the first tag allowing 3.14). Our LMCache patches are tested on 0.5.6 with Python 3.12.3 only.
- **`libcudart.so` for JIT builds:** NVIDIA's CUDA 13 runtime pip wheel (`nvidia-cuda-runtime`, under `nvidia/cu13`) ships `libcudart.so.13` without an unversioned `libcudart.so`. FlashInfer's JIT sampling link failed with `cannot find -lcudart` (2026-12-04); we added `lib/libcudart.so -> libcudart.so.13` and `lib64 -> lib` inside `nvidia/cu13` of our venv. E070 needed the same link until E091 (2026-12-05), which links the versioned library from its own cache.
- **A newer vLLM:** PR #71659 merged as `937ab38` on 2026-12-04. On that commit's files, 24 of the 26 (12-05) patches applied with zero fuzz; E083 and E084 conflicted (apply check only, 2026-12-05).

---

<a id="checked-on-2026-12-11-v2"></a>
<a id="checked-on-2026-12-12-v21"></a>
<a id="checked-on-2026-12-12-v22"></a>

## Checked on 2026-12-13 (v2.3)

- **vLLM:** the 49-patch series applies with zero fuzz to clean `23ead69` files (`apply.sh --check` CLEAN 49/49, then APPLIED) and to GitHub's files at that commit (`check-upstream.sh`: 49/49 OK).
- **Production match:** patch 49 changes the 48-patch tree exactly as our v2.3 engine commit changed our v2.2 production tree; no other file under `vllm/` differs between our v2.2 and v2.3 production trees. Patches 47–48 (against v2.1 and v2.2, 1 rewritten comment line) and 44–46 (against v2 and v2.1, 4 rewritten comment lines) were checked the same way on 2026-12-12 ([details](vllm/pr71659-23ead69/README.md#how-the-series-was-made-and-checked-2026-12-05)). Our production tree also holds the fitted head-fix file, which is not published.
- **LMCache:** this repo's series is unchanged since 2026-12-05; production also carries the unpublished 2026-12-08 LMCache change named under the production switches. Only the server's `--l1-size-gb` changed (48 → 24, v2.1); v2.2 and v2.3 changed nothing on the LMCache side (the store was emptied at each switch).
- **Not checked:** a source build of the vLLM tree; `kv_probe` on this model.

<details>
<summary><strong>Earlier check: 2026-12-11 (v2, 43 patches)</strong></summary>

- **vLLM:** the 43-patch series applies with zero fuzz to a clean checkout of `23ead69` (`apply.sh --check` CLEAN 43/43, then APPLIED) and to GitHub's files at that commit (`check-upstream.sh`: 43/43 OK). The patched `vllm/` equals the branch the patches were cut from in all 4,547 files.
- **Production match:** across all 83 files changed by v2 or the series, patches 28–43 change the 27-patch tree identically to our v2 commits on the 2026-12-05 production tree, apart from 108 rewritten comment/log lines, 6 lines reading unpublished E079 code (AR+combine gate, E105n), and one comment line edited after the 2026-12-05 rewrite ([details](vllm/pr71659-23ead69/README.md#how-the-series-was-made-and-checked-2026-12-05)). Our v2 production tree is that result minus E091 plus unpublished E079 code.
- **E105f library:** `ext/meow_gdn_split/build.py` built `_meow_gdn_split.so` on a CPU-only process (CUDA 13.2 pip toolkit, torch 2.14.0+cu132) and the library loaded; its sha256 differs from our production build's, and the rebuilt file was not run on a GPU.
- **LMCache:** this repo's series is unchanged since 2026-12-05; production also carries the unpublished 2026-12-08 LMCache change named under the production switches.
- **Not checked:** a source build of the vLLM tree; `kv_probe` on this model.

</details>

<details>
<summary><strong>Earlier check: 2026-12-05 (initial 25 → 27 patches)</strong></summary>

- **vLLM:** 25-patch series applied with zero fuzz to a clean checkout of `23ead69` and GitHub's files at that commit (`check-upstream.sh`: 25/25 OK), equaling our candidate tree in all 61 modified files under `vllm/` apart from one then-unpublished experiment (E059) and comment-only rewrites ([details](vllm/pr71659-23ead69/README.md)).
  - 2026-12-05 evening: E091 added (26 patches, `check-upstream.sh` 26/26 OK); candidate tree carries the same change.
  - 2026-12-06: E059 added as patch 27 (`check-upstream.sh` 27/27 OK); the 27 patches equal our candidate tree in all 61 files, E059 included, apart from comment-only rewrites.
- **LMCache:** 9-patch series applied with zero fuzz to `v0.5.6` (`check-upstream.sh`: 9/9 OK) and equaled our candidate tree apart from three comment lines.
- **Production match:** the candidate trees were frozen into our 2026-12-05 production engine.
- **Not checked:** a source build of the vLLM tree; `kv_probe` (the 27B KV checksum test) on this model.

</details>
