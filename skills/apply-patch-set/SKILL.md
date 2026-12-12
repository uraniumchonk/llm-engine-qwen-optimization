---
name: apply-patch-set
description: Load when you apply a model folder of this repo (for example qwen3.8-27b/vllm/v0.33.0 or qwen3.8-27b/lmcache/v0.5.6) to an installed engine or a source checkout. Covers matching the version, backing up, apply.sh check and apply, setting the switches, confirming each patch from its log line, the numeric check against the unpatched engine, and rollback.
---

# Apply a patch set

The patch sets are made for Qwen3.8-27B + DFlash2 on 2× RTX 3090
([scope](../../qwen3.8-27b/README.md)). On another model or GPU, read
[port-to-your-hardware](../port-to-your-hardware/SKILL.md) first. Commands below run from
the repo root.

## 1. Match the folder to your install

- Each version folder holds `UPSTREAM` (`repo=`, `tag=`), `series` (apply order) and the
  `.patch` files. Use the folder whose tag equals your installed version exactly:
  `python3 -m pip show vllm lmcache` (or `uv pip show`).
- The tree root is the directory that contains `vllm/` or `lmcache/`: the
  `site-packages` of the installed wheel, or a source checkout at the tag.
- vLLM and LMCache are separate folders; apply each to its own package. Our production
  runs [vllm/v0.33.0](../../qwen3.8-27b/vllm/v0.33.0/README.md) together with
  [lmcache/v0.5.6](../../qwen3.8-27b/lmcache/v0.5.6/README.md) for the 27B, and
  [vllm/pr71659-23ead69](../../qwen4-35b-a3b/vllm/pr71659-23ead69/README.md) with
  [lmcache/v0.5.6](../../qwen4-35b-a3b/lmcache/v0.5.6/README.md) for Qwen4-35B-A3B.
- A `pr<N>-<sha7>` folder targets an unreleased pull-request head: `UPSTREAM` holds the full
  commit id, and the tree root is a source checkout at that commit (we ran it on the
  precompiled library of the PR's merge base; E065a exists for that). Its switches are in
  the model README and on the cards, not in the tables of section 3.
- A `series` line may be a relative path into another model's folder (the 35B LMCache
  series starts with the 27B patches). Keep both folders; `apply.sh` and
  `check-upstream.sh` follow the path.
- LMCache 0.5.6 under torch 2.14: the PyPI wheel's CUDA extension fails to import and
  LMCache falls back to plain torch copies. Build 0.5.6 from the PyPI sdist against your
  torch first, then apply the patches to that install (error text in the LMCache card).
- `scripts/check-upstream.sh <version folder>` (needs curl and network access to
  raw.githubusercontent.com) fetches the tag's files and checks the series against them;
  every line must read OK. `NOT CHECKED` (exit 3) or no network: report the series as
  not checked.

## 2. Back up, check, apply

Apply to a separate venv or a copy of `site-packages` first, never to the one a running
production server imports. Production gets the patch set after step 5 passes, with the
operator's go-ahead.

```bash
V=qwen3.8-27b/vllm/v0.33.0
ROOT=/path/to/test-venv/site-packages   # the directory that contains vllm/

# back up every existing file the series touches (new files have no backup)
(cd "$V" && grep -h '^+++ b/' $(grep -v -E '^(#|$)' series) | sed 's#^+++ b/##' | sort -u) \
  | while read -r f; do [ -e "$ROOT/$f" ] && echo "$f"; done > touched.txt
tar -C "$ROOT" -czf pre-patch-backup.tgz -T touched.txt

scripts/apply.sh "$V" "$ROOT" --check   # CLEAN / APPLIED / CONFLICT, changes nothing
scripts/apply.sh "$V" "$ROOT"           # applies the whole series with zero fuzz
```

- `apply.sh` (needs GNU patch) first runs the whole series on a scratch copy and
  touches the tree only when every patch applies with zero fuzz.
- CLEAN: apply. APPLIED: the tree already holds the series. CONFLICT: the first failing
  patch is named and the tree is unchanged. Stop and report the output. Leave the
  `.patch` files and the target files as they are; a raised fuzz factor or a hand edit
  that forces a patch in is not a fix. A different engine version needs its own version
  folder ([optimization-method](../optimization-method/SKILL.md)).
- The patched source triggers a recompile: vLLM 0.33's compile cache keys on source. Give
  the patched engine its own `VLLM_CACHE_ROOT` if you keep an unpatched one for A/B.
- E005 changes the KV layout. Point LMCache at a fresh L2 directory before the first
  start with it.

## 3. Switches

Set these in the engine's environment and flags; the full flag set of our rig is in
the [model README](../../qwen3.8-27b/README.md#test-rig).

| Patch | Where | Value we run | Unset |
|---|---|---|---|
| E003 | vLLM env | `VLLM_TRITON_FP8_SW_DEQUANT=1`, plus `attention_backend=TRITON_ATTN` in the speculative config and `--kv-cache-dtype fp8` | upstream path |
| E005 | vLLM env | `VLLM_KV_GROUP_SIZE=16` | upstream grouping |
| E006a, E006c | none needed | on when applied; `VLLM_E006_SMALL_M=0` routes back to `F.linear` | — |
| E006b | none | on when applied | — |
| E014 | vLLM env (not the LMCache server) | `LMCACHE_MEOW_CKPT_K=4`; LMCache server with `--separate-object-groups` | every chunk stored |
| kv_probe (test only) | LMCache server env | `LMCACHE_MEOW_KV_PROBE=1` | — |
| upstream switch, not a patch | vLLM env | `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1` | custom all-reduce |

The rows above are the 2026-11-07 set. These are also set in production (E031, E030 and E033
since 2026-11-13, E034 since 2026-11-14, patch set v2 since 2026-11-28). The
vLLM 0.33.0 series is 14 lines. Unset means the upstream path, except E006a/b/c as in
the table above.

| Patch | Where | Value we run | Unset |
|---|---|---|---|
| E030 | LMCache server env | `LMCACHE_MEOW_L2_SYNC=1` | upstream index |
| E031 | vLLM env and flag | `VLLM_E031_SWA_FINE_HITS=1` and `--prefix-match-unit 64` | block-grid hits |
| E033 | server and vLLM env | `LMCACHE_MEOW_LOCAL_SKIP=1` on both; `LMCACHE_MEOW_LOOKUP_WAIT_MS=5` on vLLM | upstream lookup |
| E034 | LMCache server env | `LMCACHE_MEOW_RESERVE_FALLBACK=1`, `LMCACHE_MEOW_SYNC_EVICT=1`, with `--l2-store-policy default` | upstream reservation |
| E062 | none (connector in the vLLM process) | on when applied (in production since 2026-12-02) | — |
| E042 | vLLM env | `VLLM_TRITON_SWA_3D=1` | upstream 2D/3D choice |
| E043 | vLLM env | `VLLM_E006_FAST=1` | E006c's earlier kernel |
| E044 | vLLM env | `VLLM_DFLASH_LM_HEAD_QUANT=nvfp4` (`fp8` needs SM89 or newer) | drafter shares the bf16 lm_head |
| E045 | vLLM env | `VLLM_DFLASH_LOCAL_ARGMAX=1` | all-gather of draft logits |
| E046 | vLLM env | `VLLM_FAST_TEXT_EMBEDS=1` | multimodal merge on text steps |
| E047 | vLLM env | `VLLM_GDN_SHORT_PREFILL_MAX=256` | chunked GDN prefill |
| E052 | vLLM env | `VLLM_E052_PLAN_NO_WAIT=1` | per-step `seq_lens.cpu()` sync |
| E053 | vLLM env | `VLLM_MEOW_MARLIN_WC=1` and `VLLM_MEOW_MARLIN_LIB=<path to meow_wc.so>` | upstream `marlin_gemm` |
| upstream, not a patch | vLLM env | `VLLM_GDN_DECODE_KERNEL=triton` | default `cuda` when that path is supported |
| E059 (optional, both vLLM folders since 2026-12-06) | vLLM env, plus a proxy filter | `VLLM_MEOW_ABL_VEC=<version folder>/directions/<file>`; requests choose with `vllm_xargs {"meow_abl": a}`, or a second model name adds it (the card's serving section) | no module, upstream path |

`meow_wc.so` is built from `qwen3.8-27b/vllm/v0.33.0/ext/meow_wc/`. `apply.sh` does not
build it and does not copy it. A library rebuilt there loads; its sha256 differs from
the one our production process loads, and the rebuilt file was not run on a GPU
(checked 2026-11-28).

Qwen4-35B-A3B v2 (2026-12-11; in our production since 09:51): the switches and the
speculative config are in the
[model README](../../qwen4-35b-a3b/README.md#production-flags). Two of them need a file first:
- `VLLM_MEOW_GDN_SPLIT=1` (E105f) needs `_meow_gdn_split.so` in the patched tree. Build it with
  the engine's python: `CUDA_HOME=<toolkit> <venv>/bin/python
  qwen4-35b-a3b/vllm/pr71659-23ead69/ext/meow_gdn_split/build.py <patched tree>/vllm`. With the
  switch set and no library the engine stops at start. On 2026-12-11 the script built the
  library on a CPU-only process and the library loaded; its sha256 differs from our production
  build's.
- `VLLM_MEOW_DRAFT_VOCAB=<ids.json>` (E105c) needs your own token list (card); ours is not
  published.
- E106 is on without a switch (`VLLM_MEOW_COW_GUARD=0` turns it off; patches 43 and 44).
- E106c is on without a switch on sm_86 GPUs (`VLLM_MEOW_QSA_SM86=0` turns it off). Its tile
  table sums in another order than the default, so outputs are not bit-identical to a tree
  without it (2026-12-12, card).
- The E106 head fix (`VLLM_MEOW_HEAD_FIX=<file>`, `VLLM_MEOW_HEAD_FIX_MODE=fold`) needs a fitted
  file for your MTP weights and your E105c token list; ours is not published. Leave it unset
  without one.
- E106f is on without a switch (`VLLM_MEOW_QSA_WS_GUARD=0` turns it off; patch 47, 2026-12-12).
  It acts only when a QSA prefill logits budget does not fit: one warning line per device, "E106f
  QSA prefill workspace: ...".
- E106g has no switch of its own: it runs when `VLLM_MEOW_TURN` contains `inblock` (patch 48,
  2026-12-12). A tree with E083's `inblock` and without patch 48 can end the engine when a
  preempted request resumes; apply patch 48 or leave `inblock` out.
- E106h (patch 49, 2026-12-13) has two switches, both unset by default (unset = patch 48's
  behaviour), active only with E084's `VLLM_MEOW_KV_B4=1`: set `VLLM_MEOW_KV_B4_K` to the
  connector's `LMCACHE_MEOW_CKPT_K`. `VLLM_MEOW_KV_B4_FREE=1` turns on only with a connector that
  pins the blocks its store ops read; with this repo's LMCache series the start line "E106h B4 free
  rule ..." reads `off (the connector does not pin the blocks of its store ops)`.

- The target keeps `--attention-backend FLASHINFER`; only the drafter moves to Triton.
- E014 without `--separate-object-groups` on the server reads the null block id as
  block 0, which is wrong data. Start the server with the flag before setting K.

## 4. Confirm each patch

Start the engine and read its start log. A missing line means the patch is not active,
whatever the step time says.

| Patch | Line to find | If it is missing or wrong |
|---|---|---|
| E003 | `Triton attention: fp8 e4m3 KV via software dequant (E003)`; drafter `Capturing dflash2 CUDA graphs (FULL)` | `FP8 KV cache is not supported by the Triton attention backend` = switch unset; `type fp8e4nv not supported in this architecture` = an fp8 tensor (often the query) reached Triton |
| E005 | `E005: VLLM_KV_GROUP_SIZE overrides 5 -> 16 for layer counts [48, 16, 5]`; `GPU KV cache size` about 488,000 tokens on our rig without LMCache | `VLLM_KV_GROUP_SIZE must be a positive integer`; a divisibility ValueError; no line = another grouping path returned first |
| E006a/c | no log line: in an nsys trace `in_proj_ba` runs `_small_m_splitk_kernel` | `cutlass_80_wmma_tensorop_bf16_s161616gemm` still present. On 2026-11-04 that put the step back near 21.2 ms (Ryzen 5 5600, 250 W) |
| E006b | no log line | — |
| E014 | `LMCACHE_MEOW_CKPT_K=4 roles=['gdn', 'gdn', 'gdn', 'attention', 'drafter']` | roles all `attention`: detection failed, every chunk stored; one warning line: an exception, every chunk stored |
| E030 | `LMCACHE_MEOW_L2_SYNC: indexed N files` | no such line, or the index count disagrees with the file count |
| E031 | no `Disabling fine-grained prefix-cache hits ... SlidingWindowManager` | that line means the switch did not reach the engine |
| E042, E043, E046, E047 | no line of their own. The API server prints `Unknown vLLM environment variable detected: <name>`, which means the variable is set, not that the path ran | E043 off: nsys still shows `_small_m_splitk_kernel` rather than `_small_m_splitk_fast_kernel` |
| E044 | one line per rank: `Quantized a nvfp4 copy of the lm_head` | no such line |
| E045 | one line per rank: `Using local argmax reduction for draft token generation` | no such line |
| E052 | per rank: `E052 plan-without-wait: new wrapper` | no such line, or `true page count was outside` |
| E053 | one line per rank: `E053 whole-column Marlin on:` | `E053 whole-column Marlin off, load failed` |
| GDN kernel | `GDN spec decode kernel: triton` | the line says `cuda`, or it is absent |
| LMCache build | server start log lists kernel groups GDN `hs=560` ×3, attention `kv=2 hs=512`, drafter `nh=4 hs=256` | an `undefined symbol` import error of `lmcache.cuda_ops`: rebuild from the sdist |
| PCIe IPC | `Using ['FLASHINFER_PCIE_IPC', 'CUSTOM', 'PYNCCL'] all-reduce backends` | only `CUSTOM, PYNCCL`: the variable is not in the engine's environment |
| E105h, E105k, E105n, E105i (35B v2) | per rank `E105 exact head on:`, `E105 IPC all-gather on:` then `E105 IPC all-gather check: 16 eager calls, 0 differ`, `E105 AR+combine on (VLLM_MEOW_AR_COMBINE=1`; once `E105 MTP fc_embedding / fc_hidden replicated` | `E105 exact head off:` or `E105 IPC all-gather off:` name the reason; a nonzero spin-out count in an AR+combine check line |
| E059 | per rank: `E059 residual-direction removal on:` (27B) or `E059 direction removal on:` (35B), then `E059 runner: per-request alpha buffer on` | no such lines with the variable set: it did not reach the workers. Then check the modes: the plain model name must refuse with a client-sent flag, the second name must not, and the first request of the other mode must report 0 cached tokens |

The `about 488,000 tokens` cell for E005 is E005 alone, without LMCache, on 2026-11-03.
On 2026-11-28 the start log read 393,229 unpatched (no LMCache), 486,666 with patch set
v1 and LMCache, and 466,666 with patch set v2 and LMCache. E044's drafter lm_head copy
is one reason the v2 pool is smaller (489,333 → 470,666 on the E044 test instance).

Per-patch failure signs in full: the "Signs it is off or broken" line of each card.

## 5. Numeric check

Run on a test instance, the same day, against the unpatched engine with the same flags.
Tools and rules: [measurement](../measurement/SKILL.md).

1. Step time: `step_probe.py --types code,prose,mixed --max-tokens 300 --conc 1 --reps 2`.
   Ours, one request, greedy, without LMCache: 27.10–27.47 ms unpatched 0.33.0, 19.74–19.91
   ms with E003, E005 and E006a/b/c (2026-11-03 to 2026-11-04, Ryzen 5 5600, 250 W;
   [results](../../qwen3.8-27b/results/README.md#adopted-path)). 2026-11-28, Ryzen 9 5900X,
   300 W, same probe shape: 25.11–26.03 ms unpatched, 18.25–18.29 ms with patch set v1,
   15.81–15.84 ms with the 14-line series (v2). Those three are min–max of `step_ms_wall`.
   The medians of the six unpatched runs and of the six v2 runs are 25.42 ms and
   15.83 ms.
2. Greedy identity for E003 and E005 (drafter backend and KV layout): the texts that
   `step_probe.py --out` saves should match the unpatched run; ours were 6/6 for each.
3. Decode logits for E006 (target math): `logit_diff.py gen` on both builds and on the
   unpatched build with one extra concurrent request, then `gcmp`. Ours: KL 4.11e-4 for
   E006c off vs on, floor 1.72e-4, about 4.5e-4 between two builds of the same code.
   Judge your KL against your own floor.
4. LMCache with E014: run a workload twice with `kv_probe` on a test server; every
   retrieve digest equals its store digest (ours: 932 of 932). L2 should hold fewer GDN
   than attention objects (ours 44 vs 146 at K=4).

A patch that shows its log line but fails its numeric check stays off.

## 6. Rollback

- Switch level, no reinstall: unset `VLLM_TRITON_FP8_SW_DEQUANT` (and move the drafter
  back to its old backend), unset `VLLM_KV_GROUP_SIZE`, unset `LMCACHE_MEOW_CKPT_K` or set
  0, set `VLLM_E006_SMALL_M=0`. E003, E005 and E014 then run upstream code paths; E006a/c
  route to `F.linear`. E006b has no switch. 2026-11-28: also unset each variable in the
  second table of section 3, including `VLLM_MEOW_MARLIN_LIB`. E042–E047, E052 and E053
  then run the upstream path. `VLLM_GDN_DECODE_KERNEL` goes back to `cuda` where that
  path is supported.
- File level: restore the backup and delete the files the series created
  (`small_m_bf16_gemm.py` for vLLM 0.33.0, `meow_checkpoint.py` for LMCache 0.5.6,
  and, since 2026-11-28, `vllm/v1/attention/backends/meow_e052.py` and
  `vllm/v1/worker/gpu/meow_step_timing.py`). E042–E047 and E053 edit files that already
  exist; the backup puts those bytes back. `ext/meow_wc/` is not part of the series:

```bash
tar -C "$ROOT" -xzf pre-patch-backup.tgz
rm -f "$ROOT/vllm/model_executor/layers/mamba/gdn/small_m_bf16_gemm.py" \
      "$ROOT/vllm/v1/attention/backends/meow_e052.py" \
      "$ROOT/vllm/v1/worker/gpu/meow_step_timing.py"
scripts/apply.sh "$V" "$ROOT" --check   # must now report CLEAN
```

- Or reinstall at the same version: vLLM from its PyPI wheel; LMCache 0.5.6 under torch
  2.14 by rebuilding from the PyPI sdist against your torch (section 1), because its wheel
  falls back to plain torch copies there. Then confirm the LMCache build line in section 4.
- KV layout: after E005 is off, the KV layout is upstream's again; L2 objects written with
  group size 16 belong to the other layout. Use the L2 directory that matches the layout
  you run.
- Compile cache: unpatched source compiles again (or reuses the unpatched cache root).

## 7. Report

End with:

- the version folder, its upstream tag, and the installed engine versions;
- the `apply.sh --check` output, and the `check-upstream.sh` result or "not checked";
- per patch, the start-log line found (section 4), or "missing";
- the numeric check per class (section 5): step-time range with n, greedy outputs
  identical k/N, KL with its noise floor and token counts, `kv_probe` digests equal k/N;
- every environment variable and flag you set, and how to undo each (section 6).
