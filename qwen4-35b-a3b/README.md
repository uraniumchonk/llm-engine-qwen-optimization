# Qwen4-35B-A3B on 2× RTX 3090

vLLM and LMCache patches for **Qwen4-35B-A3B**—a mixture-of-experts model with Gated DeltaNet (GDN), QSA sparse-attention layers, a per-layer n-gram embedding table (PLE), and a one-layer MTP head—served with MTP speculative decoding. Live in our production since **2026-12-05 07:47**, replacing Qwen3.8-27B; the current production stack, **v2** (patches 28–43: E100, E105a–n, E106), since **2026-12-11 06:05**.

Agents start at [`AGENTS.md`](../AGENTS.md). All experiments and measured tables live in [`results/README.md`](results/README.md).

---

## Scope: one model, one rig

- **Model:** Qwen4-35B-A3B — 40 layers (`10 × (3 GDN + 1 QSA)`), 256 routed experts (8 routed + 1 shared active per token), 10M-row PLE n-gram table, 1 MTP layer.
  - Checkpoint: [`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) — routed experts INT4 (`compressed-tensors`, group 32), PLE table FP8 (20.48 GB), everything else BF16.
  - Our production model folder (in use since 2026-12-07, v1 and v2 alike) is that checkpoint with two changes: the MTP layer replaced by Qwen's updated MTP weights ([`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), "Update MTP weights (1207)", 2026-12-07; its experts quantized INT4 group 32 like the checkpoint's, the other MTP tensors BF16; main weights unchanged), and the `zh_hant` component of [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) v2.0 merged into `lm_head` at scale 1.0 (it lowers Simplified-Chinese tokens in Traditional-Chinese answers). The 2026-12-05 numbers below are from the checkpoint as published; the v2 table is from the production folder.
- **Machine:** 2× RTX 3090 (`sm_86`), tensor parallel 2 over PCIe with peer-to-peer on (no NVLink bridge: a PCIe switch between the cards and NVIDIA's open kernel modules with the GeForce P2P patch, [hardware/pcie-p2p.md](../hardware/pcie-p2p.md)); PLE table read from an NVMe SSD.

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
| **vLLM PR #71659**<br>*(head 23ead69)* | [`vllm/pr71659-23ead69`](vllm/pr71659-23ead69/README.md) | • Bring-up: E065a, E065b<br>• Ported: E006a/b/c, E043–E047, E058<br>• New: E066–E075, E077, E080, E081, E083, E084<br>• Fix: E091, not in the production build<br>• Uncensored switch: E059<br>• v2: E100, E105a–n, E106 (research tools among them off) *(43 patches)* | Production<br>*(since 2026-12-05; v2 since 2026-12-11)* |
| **LMCache 0.5.6** | [`lmcache/v0.5.6`](lmcache/v0.5.6/README.md) | • 27B set: E014, E030, E033, E034, E062<br>• New: E041, E078, E084, E085 *(9 patches)* | Production<br>*(since 2026-12-05)* |

### v2 against v1 (2026-12-11, one window)

v1 = production from 2026-12-05 to 2026-12-11 (27 patches, MTP 3 drafts at 1–2 requests and 2
from 3 up, greedy drafts); v2 = the current production (43 patches, MTP 4 drafts at 1–2 requests
and 2 from 3 up, probabilistic drafts, block verification). Same model folder, both in one window,
no unpublished code switched on. Details: [results](results/README.md#v2-against-v1-2026-12-11-one-window).

| Metric | v1 | v2 |
|---|---|---|
| **Decode tok/s, sampled replay of our traffic**<br>*(1 req, 41 agent requests, not published)* | 339.7 | **387.9** (+14.2%) |
| **Decode step**<br>*(same replay)* | 8.56 ms | **8.24 ms** |
| **Accepted draft tokens per step**<br>*(same replay)* | 1.919 | **2.211** |
| **Aggregate tok/s at temperature 0**<br>*(six bench prompts, 1 / 2 / 4 / 8 req)* | 322.3 / 488.5 / 781.1 / 1,171.2 | 340.1 / 481.0 / 817.5 / 1,171.2 |
| **KV pool**<br>*(production engine, 262,144 max context)* | 584,403 tokens | 561,182 tokens |

One run per version. The replay and the typev2 suite (results page) are the v2-vs-v1 comparison;
the temperature-0 sweep repeats the 2026-12-05 method and undersells v2, whose probabilistic
drafts lose about 10% on temperature-0 requests (E105g card).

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
| **GPUs** | 2× RTX 3090 (sm_86), TP2 over PCIe, no NVLink bridge<br>Same machine and GPU settings as [Qwen3.8-27B test rig](../qwen3.8-27b/README.md#test-rig) |
| **GPU interconnect** | Both cards in x16 slots of a PCIe Gen4 switch (Broadcom PEX88096), `nvidia-smi topo` PXB; P2P OK, about 26 GB/s per direction<br>Driver 610.43.02, NVIDIA open kernel modules with the GeForce P2P patch ([hardware/pcie-p2p.md](../hardware/pcie-p2p.md)) |
| **CPU / RAM** | Ryzen 9 5900X, 125 GB |
| **Storage** | PLE table files on a separate PCIe 4.0 NVMe SSD;<br>rest of checkpoint on another NVMe |
| **Engine stack** | vLLM PR #71659 tree on the merge base's precompiled library<br>PyTorch 2.14.0+cu132, FlashInfer 0.7.6, Python 3.12.3<br>CUDA 13 toolkit for JIT builds from NVIDIA's pip wheels (`nvidia-cuda-nvcc`, `nvidia-cuda-runtime` 13.2, installed under `nvidia/cu13`) |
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
--speculative-config '{"method":"mtp","num_speculative_tokens":4,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4","num_speculative_tokens_per_batch_size":[[1,2,4],[3,512,2]],"draft_sample_method":"probabilistic","rejection_sample_method":"block"}' \
--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,128,256,512]}' \
--reasoning-parser qwen4 \
--tool-call-parser qwen4 \
--enable-auto-tool-choice
```

The speculative config is v2's (2026-12-11): 4 drafts at 1–2 requests, 2 from 3 up,
probabilistic drafts with block verification (E105g). v1 ran
`"num_speculative_tokens":3,"num_speculative_tokens_per_batch_size":[[1,2,3],[3,512,2]],"use_local_argmax_reduction":true`
from 2026-12-07 and `"num_speculative_tokens":2` with local argmax before that (the 2026-12-05
numbers).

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
```

**LMCache server process:**

```bash
LMCACHE_MEOW_RETRIEVE_RELOCK=1
LMCACHE_MEOW_L2_SYNC=1
LMCACHE_MEOW_LOCAL_SKIP=1
LMCACHE_MEOW_RESERVE_FALLBACK=1
LMCACHE_MEOW_SYNC_EVICT=1
```

> v2 (2026-12-11) runs the same production tree layout: the 43 patches minus E091 (our venv has the `libcudart.so` link instead) plus the unpublished E079 code below. The vLLM process also sets two switches of an LMCache change from 2026-12-08 that this repo does not have yet (`LMCACHE_MEOW_OFFER_PIN=1`, `LMCACHE_MEOW_HIT_OFFER=1`); In the v1/v2 window both versions ran with the same test LMCache server pair.
>
> Our production engine also carries unpublished research code (E079: direction files with several candidate sets, activation capture, norm-preserving and rank-k projection rows); none of it was switched on in the measurements on the results page. It serves the uncensored name in E059's mode (one set, rank 1); the E059 card names the tree behind each of its numbers. Measurements are single runs or two interleaved runs per arm on this rig under the dates given; same-config runs differ by up to about ±5% per level.


### Before you change these for your machine

What we measured on this rig for the settings readers change first (2026-12-04 and 12-05):

- **P2P and the PCIe all-reduce.** These cards have no NVLink bridge and run P2P over a PCIe
  switch. On the PR tree without our patches (MTP 1, one run per level), FlashInfer PCIe IPC
  all-reduce ran 10–15% above `NCCL_P2P_DISABLE=1` + `--disable-custom-all-reduce` at 1 request
  and 12.5–30.7% above it at 4, 6, 12, 16 and 24 requests (54.6% at 8, where the P2P-off arm read
  below its own 6-request level). Run `nvidia-smi topo -p2p r` before you turn either
  off; how our GeForce cards get P2P: [hardware/pcie-p2p.md](../hardware/pcie-p2p.md).
- **KV cache dtype.** FP8 KV grew the pool from 343,188 to 563,055 tokens and ran 5.6–8.8% slower
  at 1–8 requests ([results](results/README.md#speed-against-the-baselines-2026-12-05-one-window-one-run-per-level));
  we run BF16 KV.
- **MTP depth.** MTP 3 ran 224.99 / 350.15 / 611.56 / 852.87 tok/s against MTP 2's 232.18 /
  372.75 / 635.00 / 1,001.93 at 1/2/4/8 requests (2026-12-04, PR tree with E045–E047, E058 and
  E066, one window, one run per level). Depths 5–8 stop at an upstream assert on the QSA
  draft-token ring (vLLM issue #54552 and fix PR #54912, both open on 2026-12-05).
  2026-12-07 to 12-11 (Qwen's 12-07 MTP weights): production ran 3 drafts at 1–2 requests and 2
  from 3 up; v2 runs 4 and 2 with probabilistic drafts. At 2 requests with probabilistic drafts,
  4 drafts were no faster than 3 (2026-12-10, sampled replay, one window, two interleaved runs:
  aggregate 285.8 / 274.5 tok/s with 3 drafts, 279.2 / 270.1 with 4); v2 runs 4 at 2 requests. Requests at temperature 0 lose about 10% with
  probabilistic drafts (E105g card).
- **`--prefix-cache-retention-interval`.** vLLM requires a multiple of the scheduler block size
  and prints both numbers when it is not. vLLM set the attention block to 1,088 tokens with BF16
  KV and 2,176 with FP8 KV here; 4352 is a multiple of both.
- **PLE table on NVMe or in RAM.** On this rig (Ryzen 9 5900X, 12 cores; WD SN850X), NVMe with
  E066 + E072 matched pinned host RAM within the run spread
  ([results](results/README.md#ple-table-on-nvme-vs-in-ram-2026-12-05-two-runs-per-arm)). The
  reader goes through the OS page cache (buffered `pread`), and `VLLM_MEOW_PLE_THREADS` counts
  threads per process (32 × 2 TP ranks = 64 here). Not tested: fewer CPU cores, other SSDs, a
  host short of free RAM. A reader with an 8-core CPU reported pinned RAM 13–22% faster than
  NVMe at 1–4 requests (Reddit comment, 2026-12-05; GPU model, SSD and switch settings not
  stated).
- **Python and LMCache.** LMCache 0.5.6 declares `requires-python = ">=3.10,<3.14"`; 0.5.7 is
  the first tag that allows 3.14. Our LMCache patches are tested on 0.5.6 with Python 3.12.3 only.
- **`libcudart.so` for JIT builds.** NVIDIA's CUDA 13 runtime pip wheel (`nvidia-cuda-runtime`,
  installed under `nvidia/cu13`) ships `libcudart.so.13` without an unversioned `libcudart.so`. FlashInfer's JIT link of its sampling module failed with
  `cannot find -lcudart` (2026-12-04); we added `lib/libcudart.so -> libcudart.so.13` and
  `lib64 -> lib` inside `nvidia/cu13` of our venv. E070's build needed the same link until E091
  (2026-12-05), which links the versioned library from its own cache.
- **A newer vLLM.** PR #71659 merged as `937ab38` on 2026-12-04. On that commit's files, 24 of
  the 26 patches apply with zero fuzz; E083 and E084 conflict (apply check only, 2026-12-05).

---

## Checked on 2026-12-11 (v2)

- **vLLM:** the 43-patch series applies with zero fuzz to a clean checkout of `23ead69` (`apply.sh --check` CLEAN 43/43, then APPLIED) and to GitHub's files at that commit (`check-upstream.sh`: 43/43 OK). The patched `vllm/` equals the branch the patches were cut from in all 4,547 files.
- **Production match:** for each of the 83 files that v2 or the series changes, patches 28–43 change the 27-patch tree exactly as the v2 commits changed our 2026-12-05 production tree, apart from 108 rewritten comment and log lines, 6 lines where the v2 code read unpublished E079 code (AR+combine gate, E105n), and one comment line v2 edited after the 2026-12-05 rewrite ([details](vllm/pr71659-23ead69/README.md#how-the-series-was-made-and-checked-2026-12-05)). Our v2 production tree is that result without E091 and with the unpublished E079 code.
- **E105f library:** `ext/meow_gdn_split/build.py` built `_meow_gdn_split.so` on a CPU-only process (CUDA 13.2 pip toolkit, torch 2.14.0+cu132) and the library loaded; its sha256 differs from our production build's, and the rebuilt file was not run on a GPU.
- **LMCache:** this repo's series is unchanged since 2026-12-05; production also carries the unpublished 2026-12-08 LMCache change named under the production switches.
- **Not checked:** a source build of the vLLM tree; `kv_probe` on this model.

## Checked on 2026-12-05

- **vLLM:** 25-patch series applies with zero fuzz to a clean checkout of `23ead69` and to GitHub's files at that commit (`check-upstream.sh`: 25/25 OK). The result equals our candidate tree in all 61 modified files under `vllm/`, apart from one experiment then unpublished (E059) and comment-only rewrites ([details](vllm/pr71659-23ead69/README.md)).
  - 2026-12-05 evening: E091 added (26 patches, `check-upstream.sh` 26/26 OK); our candidate tree carries the same change.
  - 2026-12-06: E059 added as patch 27 (`check-upstream.sh` 27/27 OK); the 27 patches equal our candidate tree in all 61 files, E059 included, apart from comment-only rewrites.
- **LMCache:** 9-patch series applies with zero fuzz to `v0.5.6` (`check-upstream.sh`: 9/9 OK) and equals our candidate tree apart from three comment lines.
- **Production match:** the candidate trees are the ones our production engine was frozen from on 2026-12-05.
- **Not checked:** a source build of the vLLM tree; `kv_probe` (the 27B KV checksum test) on this model.
