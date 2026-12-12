---
name: port-to-your-hardware
description: Load when you want the approach of this repo on your own GPUs, model, drafter or quantization instead of our exact rig. Inventory to take first (GPU arch and sm, memory, interconnect and P2P, CPU, layer types and counts, drafter, quantization), a per-patch table of which conditions make each patch transfer as is, need a re-derived constant, or not apply, how to re-derive E005, E006 and E014 constants, and where to start measuring top down.
---

# Port to your hardware

The patches in [qwen3.8-27b](../../qwen3.8-27b/README.md) were made for one model on one
rig, and we test nothing else. What transfers is the method and the conditions each
patch depends on. Take the inventory, decide per patch with the table, re-derive the
constants ([references/derive-constants.md](references/derive-constants.md)), then
measure your own baseline before you apply anything. Our numbers are a reference for
the shape of the problem, not a prediction for your setup.

## 1. Inventory first

Write each item down with the command output before the first experiment.

| Item | How to read it | Ours |
|---|---|---|
| GPU, arch, sm | `nvidia-smi --query-gpu=name,compute_cap,memory.total,power.limit --format=csv` | 2× RTX 3090, 8.6, 24 GB class, 250 W |
| Clocks under load | `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,clocks_throttle_reasons.active --format=csv -lms 200` during decode | SM 1,545–1,575 MHz, memory 9,501 MHz, software power cap active |
| Interconnect and P2P | `nvidia-smi topo -m`, `nvidia-smi topo -p2p r`, BAR1 size in `nvidia-smi -q` | PXB (one PCIe switch), gen4 x16, P2P OK without NVLink (open kernel modules + GeForce P2P patch, [hardware/pcie-p2p.md](../../hardware/pcie-p2p.md)), BAR1 32768 MiB |
| CPU | `lscpu`; governor in `/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` | 6 cores / 12 threads, `performance` |
| Model layer types and counts | model `config.json` (layer type list, hidden size, head counts and dims) or the KV planner's start log | 48 GDN (`linear_attention`) + 16 `full_attention`, hidden 5120, GDN 48 value heads / 16 key heads of dim 128, attention 4 KV heads of dim 256, vocabulary 248,320 |
| Drafter | speculative config: method, layers, attention type and window, tokens | DFlash2, 5 sliding-window layers, window 2048, 7 tokens |
| Quantization | checkpoint `quantization_config`: method, bits, group, symmetry, ignore list | AWQ-INT4 (compressed-tensors, asymmetric uint4 with zero points, group 32); `in_proj_ba`, embeddings, lm_head and the GDN output projection of layer 0 stay bf16 |
| Engine and kernels | `pip show vllm lmcache torch triton flashinfer-python`; start log lines for attention backend, all-reduce backends, linear kernel, CUDA graph mode | vLLM 0.33.0, LMCache 0.5.6, torch 2.14.0+cu132, Triton 3.8.0, FlashInfer 0.7.2.post1; Marlin |
| KV layout | start log: `GPU KV cache size`, `Add N padding layers`, the KV cache group count | 394,971 tokens and 15 groups before E005 |

2026-11-28 correction: the 250 W cell and the 6 cores / 12 threads cell are the
Ryzen 5 5600 rig, through 2026-11-16. Since 2026-11-17 the CPU is a Ryzen 9 5900X
and the GPU power limit is 300 W. This note does not record that CPU's core count.
The clock row was read under the 250 W cap (E022). Power-limit and unlock A/B:
`qwen3.8-27b/results/README.md` (Dead ends, last paragraph). KV pool that day: 393,229 unpatched, no LMCache; 486,666 for patch set v1 and
466,666 for patch set v2 (the v0.33.0 card's LMCache-off table; the live server with
LMCache prints the same v1 and v2 figures). 394,971 is the pre-E005 reading (E004).

Also measure, before any patch: the spec and no-spec step time, tokens per step per
prompt type, the KV pool ([measurement](../measurement/SKILL.md)).

## 2. Patch by patch

| Patch | Condition on your setup | Verdict |
|---|---|---|
| E003 Triton fp8 KV, software decode | GPU below SM89, fp8 e4m3 KV, and a component (our drafter) that you want on `TRITON_ATTN` | transfers as is; the code path is off on SM89+ and on non-CUDA platforms |
| | SM89 or newer | does not apply: Triton has native fp8 there |
| | e5m2 KV or bf16 KV | does not apply (the bit trick is e4m3fn only) |
| | your drafter on FlashInfer has no blocking `seq_lens.cpu()` in its build and gets a full CUDA graph | measure first; the reason for E003 may be absent (on sm86 the FlashInfer TRTLLM path is unavailable; other archs differ and we did not measure them) |
| E005 KV group size | hybrid model whose smallest bucket is a small drafter sliding-window bucket and the start log prints `Add N padding layers` for target buckets | re-derive the group size |
| | no drafter, or the planner's group size already divides every target bucket | does not apply |
| | an external KV store (LMCache) | a new group size needs a fresh store directory and a connector that maps several groups |
| E006a/c small-M GEMM | a bf16 linear left unquantized whose shape gets a poor cuBLAS kernel at your spec-decode M (check nsys) and M ≤ 16 | re-derive: confirm the shape, M and the kernel cuBLAS picks; the Triton path runs only for bf16, 2-D input, no bias, M ≤ 16 |
| | M above 16 at your batch (requests × (speculative tokens + 1)) | does not apply at that batch; widen the bound only after a kernel test |
| E006b GDN views | vLLM's Qwen GDN layer with speculative decoding | transfers as is; measured only together with E006a/c |
| E014 checkpoint store | hybrid recurrent model, LMCache multiprocess server with `--separate-object-groups`, GDN groups plus one attention group and one drafter sliding-window group (what we tested) | re-derive K and the drafter window chunks; check the roles log line; other group mixes are untested |
| | server without `--separate-object-groups` | do not enable: a null block id is read as block 0, which is wrong data |
| | LMCache blend mode | does not apply on 0.5.6 with separate groups for this kind of model |
| PCIe IPC all-reduce (upstream switch) | tensor parallel 2 over PCIe with P2P | try it: −0.3 to −0.6 ms per step for us, KL 4.64e-4 |
| | tensor parallel above 2 | we have not checked whether it runs; the kernel we saw is TP2-specific |
| Drafter on `TRITON_ATTN` (flag, needs E003 on sm86 with fp8) | the drafter's attention backend syncs or runs eager (start log) | try it; it was our largest single gain (about 5 ms per step) |

2026-11-28: the vLLM 0.33.0 series is 14 lines. The table above is the 2026-11-04
set. Later patches, one condition each; the cards have the rest.

| Patch | Condition on your setup | Verdict |
|---|---|---|
| E031 | `--prefix-match-unit 64`, and copy-on-write of a shared page | transfers when the switch and the flag are both set; unset stays on the block grid |
| E042 | non-causal sliding window, Triton, `max_seqlen_q` ≤ 8, on top of E003 | any failed condition stays on upstream's 2D/3D choice |
| E043 | the E006 small-M GEMM, M ≤ 16; default split-K 80 was chosen for 82 SMs | `VLLM_E006_SMALL_M=0` still wins |
| E044 | the drafter shares an unquantized bf16 lm_head; on SM86 the value is `nvfp4` (`fp8` needs SM89 or newer) | the copy costs memory (357.6 MB per GPU; one test instance 489,333 → 470,666 tokens) |
| E045 | DFlash, greedy drafting, tensor parallel above 1 | probabilistic sampling does not take the path |
| E046 | text-only steps on a model that also accepts images | no step change measured (2026-11-28); an image request must still match the switch off |
| E047 | short GDN prefill; the threshold is that step's total prefill tokens (we use 256) | two short prefills that sum past it stay on the upstream path |
| E052 | FlashInfer 0.7.2.post1, page size 64, slack of at most 7 tokens | not measured above 4 requests or with preemption |
| E053 | Marlin W4A16, M ≤ 8, N 3584–17408, K 1024–17408, group 32, sm_80 SASS | a failed load falls back to upstream; sources in `qwen3.8-27b/vllm/v0.33.0/ext/meow_wc/`; `apply.sh` does not build the library |
| GDN `triton` | upstream switch, no patch file | v1 left it off after E023 (no gain with PCIe IPC, 2026-11-04); v2 sets it again |
| E030 | nixl flat L2 | flat layout only |
| E033 | skip chunks the engine already holds | the connector must send `meow.local_hit_tokens` |
| E034 | keep stored chunks in the in-memory tier | fetching policy `prefix`; unset is upstream |
| E062 | LMCache MP connector with kv role `kv_both` on an LMCache without upstream #5938 | drop it when your `lmcache_mp_connector.py` has `store_scheduled` (0.5.9rc3 has it) |
| E059 (2026-12-06) | a direction file for your exact model: the shipped 27B file has 5,120 entries for Qwen3.8-27B, the 35B file 40 × 2,048 for Qwen4-35B-A3B | another model needs its own direction (the 27B script recovers one from an abliterated checkpoint's weights; the 35B port reads a heretic-format file); re-measure refusal and harmless-text KL against your own rerun floor, the 35B did not pass our quality gate |

Card details for every patch, including the "Keep when porting" lines:
[vllm/v0.33.0](../../qwen3.8-27b/vllm/v0.33.0/README.md),
[vllm/v0.28.0](../../qwen3.8-27b/vllm/v0.28.0/README.md),
[lmcache/v0.5.6](../../qwen3.8-27b/lmcache/v0.5.6/README.md).

Qwen4-35B-A3B patches ([cards](../../qwen4-35b-a3b/vllm/pr71659-23ead69/README.md)): the
fused MoE kernels (E070, E074, E081) are compiled with `-arch=sm_86` and laid out for 82 SMs
and this model's expert shapes; the dense GEMM plans (E067) were measured per (N, K, M) on one
RTX 3090. On another GPU or model, re-measure the plans and re-tune the kernels, or leave the
switches unset. E066/E072 assume the PLE table on a disk with fast 4 KiB random reads; with
enough host RAM, upstream `cpu_offload` measured the same speed for us. E065a is needed only
on the merge base's precompiled library. E059 there projects only the six attention outputs its
file weights; the hook sits after out_proj's all-reduce and needs TP without pipeline,
prefill-context or sequence parallelism.

The v2 patches (2026-12-11) carry these constants: E100's mask 32 was chosen on one RTX 3090
(other masks were slower or equal there); E105f's split count follows a one-wave rule for 82 SMs
at 2 CTAs per SM, builds for SM86 only (`ext/meow_gdn_split/build.py`) and assumes 128 × 128
fp32 GDN states with two value heads per key head; E105c's 64K token list is ranked on our own
outputs, so build yours from your traffic; E105g's `VLLM_MEOW_DRAFT_TRUNC_KMAX=32` is exact only
for requests with `top_k ≤ 32`; E105h applies only to steps whose rows sample from at most 20
tokens; E105k and E105n need P2P between exactly two GPUs (TP2) and E105n the hyper-connection
shape 4 × 2048 of this model. E106 is engine-core code and model-independent; on a vLLM with
upstream PR #69899 drop it (patches 43 and 44). E106c's tiles were swept for this model's QSA
shape at TP2 on one RTX 3090: sweep again for other shapes or GPUs. The E106 head fix needs a
file fitted for your MTP weights and token list (card). E106f and E106g (2026-12-12) are
engine-exit fixes: keep E106g whenever you keep E083's `inblock`; E106f is a fallback, so size
`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` and the memory utilization for your cards first. E106h
(2026-12-13) follows the connector's checkpoint rule: set `VLLM_MEOW_KV_B4_K` to your
`LMCACHE_MEOW_CKPT_K`, or leave both its switches unset.

## 3. Where to start, top down

1. Baseline on your rig: spec step, no-spec step, tokens per step per prompt type, KV
   pool, GPU utilization during decode. The spec minus no-spec gap is what speculation
   costs you; ours was 13.4 ms on 0.28 and 5.0–5.7 ms on 0.33 with E003, E005 and
   E006 (2026-11-04). The 14-line series was not split the same way.
2. Read the start log for the cheap wins first: drafter attention backend and CUDA graph
   mode (`running the draft eagerly`), KV padding warnings, all-reduce backends.
3. nsys census of one spec step against one no-spec step at the same request count;
   rank kernel classes by the difference ([engine-internals](../engine-internals/SKILL.md)).
   Look first at: GPU idle before the target graph, the drafter's second lm_head read,
   small-M bf16 GEMMs, all-reduce.
4. CPU side without a profiler if GPU idle remains; profilers inflate exactly that part.
5. Then capacity (group size, speculative slots), then the KV store (LMCache object
   groups, checkpoints).
6. Per change: the loop in [optimization-method](../optimization-method/SKILL.md),
   validation by class in [measurement](../measurement/SKILL.md).

What does not transfer: our step times, KV pools, KL values (measure your own noise
floor; on a MoE model also your rerun floor between server starts, see
[measurement](../measurement/SKILL.md) rule 8), LMCache L2 directories (layout-specific), compile caches.

Not tried on our rig: locked memory clocks. 2026-11-28 correction: "power limits above
250 W" and "unlocking the half-rate tensor mode" are superseded. GPU0/1 run at 300 W since
2026-11-17 and with that mode unlocked since 2026-11-21 (gpu-unlock kernel module); every 2026-11-28 number
was measured that way, so a locked card at 250 W prefills slower (A/B numbers in
`qwen3.8-27b/results/README.md`).
