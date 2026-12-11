# LMCache 0.5.6 for Qwen4-35B-A3B

Upstream: `LMCache/LMCache` tag `v0.5.6`. Apply order: [`series`](series). The series starts with
the five Qwen3.8-27B patches of this LMCache version, named by relative path
(`../../../qwen3.8-27b/lmcache/v0.5.6/`, cards in
[that folder](../../../qwen3.8-27b/lmcache/v0.5.6/README.md)), then adds the four patches here.
`apply.sh` and `check-upstream.sh` read those paths as written; keep both model folders together.

In our production since 2026-12-05 07:47 with [vLLM PR #71659](../../vllm/pr71659-23ead69/README.md),
as a separate LMCache server for this model. Rig, flags and results: [model README](../../README.md).

| Patch | Switch | In production | Files (under `lmcache/`) |
|---|---|---|---|
| E014, E030, E033, E034, E062 | as on their cards | yes (`LMCACHE_MEOW_CKPT_K=4`, `L2_SYNC`, `LOCAL_SKIP`, `LOOKUP_WAIT_MS=5`, `RESERVE_FALLBACK`, `SYNC_EVICT`) | see the Qwen3.8-27B folder |
| E041 | none (with E033's `LMCACHE_MEOW_LOOKUP_WAIT_MS`) | yes | `integration/vllm/vllm_multi_process_adapter.py` |
| E078 | none (new-API groups only) | yes | `integration/vllm/kv_cache_group_edits.py`, `kv_cache_groups.py`, new `meow_vllm_groups.py`, `meow_checkpoint.py`, `lmcache_mp_connector.py` |
| E084 | `LMCACHE_MEOW_EVICT_STORED=1` (vLLM process) | yes | `integration/vllm/lmcache_mp_connector.py`, `vllm_multi_process_adapter.py` |
| E085 | `LMCACHE_MEOW_RETRIEVE_RELOCK=1` (server) | yes | `v1/distributed/storage_manager.py`, `v1/multiprocess/modules/lmcache_driven_transfer.py` |

Server flags we run: `--chunk-size 1088 --separate-object-groups --l1-size-gb 24
--l2-store-policy default --l2-adapter nixl_store_dynamic` (POSIX, direct I/O, 600 GB). The vLLM
side uses `LMCacheMPConnector` with `kv_load_failure_policy: recompute` (an upstream vLLM option;
the default `fail` ends the request with an internal error when a retrieve fails).

L1 is 24 GiB since 2026-12-12 (48 before): a full KV pool of the vLLM side (561,182 tokens) is
12.5 GiB of cached attention objects, so 24 GiB holds it with room; a key read back from the NVMe
tier costs a median 2.4 ms.

Python: LMCache 0.5.6 declares `requires-python = ">=3.10,<3.14"` (0.5.7 is the first tag that
allows 3.14). We build and run it with Python 3.12.3; the series is untested on later LMCache
versions.

## How the series was made and checked (2026-12-05)

- Base: the LMCache 0.5.6 package files we run; the 12 existing files the series touches equal the
  v0.5.6 tag on GitHub byte for byte (2 files are created by the series).
- On a clean copy of that base: `apply.sh --check` CLEAN (9 of 9), apply OK. Against our
  candidate tree, 2 of 14 changed files differ, in three comment lines where review-finding
  labels were removed.
- `check-upstream.sh qwen4-35b-a3b/lmcache/v0.5.6` on 2026-12-05: 9 of 9 OK.

## Cards

### E041 Stop the lookup wait loop at the first None status reply
- Switch: none; acts when E033's `LMCACHE_MEOW_LOOKUP_WAIT_MS` is above 0.
- Files: `integration/vllm/vllm_multi_process_adapter.py`.
- Problem: with E033's wait budget, `check_lookup_result` kept polling after the server had
  answered that it has no status for the lookup, repeating RPCs and waits.
- Change: the loop ends at the first None status reply.
- Measured: not measured on its own; the Qwen3.8-27B page lists E041 as not part of its v2 set.
- Written by: Claude.

### E078 LMCache for vLLM's new KV cache group API
- Switch: none. Old-API groups (Qwen3.8-27B on vLLM 0.33.0) take the unchanged code path.
- Files: `integration/vllm/kv_cache_group_edits.py`, `kv_cache_groups.py`, new `meow_vllm_groups.py`,
  `meow_checkpoint.py`, `lmcache_mp_connector.py`.
- Problem: PR #71659 describes cache groups through a new `KVCacheGroup` API (manager config,
  several specs per group). Qwen4-35B-A3B has GDN state, PLE state, QSA main KV, a QSA raw-key
  ring, an indexer cache and the MTP layer's KV; LMCache 0.5.6 cannot register them.
- Change: groups are classified by manager: a prefix-caching Mamba manager is a one-block
  recurrent window (GDN, PLE), a circular buffer or a non-transferable group is scratch (not
  stored), the rest is attention (views permuted to LMCache's layout). E014's checkpoint roles
  follow the same classes. State stores take the exact block of each retained boundary state from
  the offers vLLM puts in the scheduler output, instead of reading the block table by position.
- Keep when porting: depends on the PR's API; recheck when the PR changes or merges.
- Measured (2026-12-05, chunk 1088, retention 4352, two rounds): full load cached 4,352 of 4,352
  tokens, generated tokens identical (32 of 32), KL max 2.1e-5 and 1.1e-4 against a recompute.
- Written by: Claude.

### E084 Report stored GDN/PLE state blocks to vLLM
- Switch: `LMCACHE_MEOW_EVICT_STORED=1` in the vLLM process (scheduler-side connector).
- Files: `integration/vllm/lmcache_mp_connector.py`, `vllm_multi_process_adapter.py`.
- Change: per store operation the connector records which state blocks it reads, keeps per-op
  receipts from the workers, and reports a block to vLLM only when every store op that read it is
  confirmed; failed or unconfirmed ops report nothing. The vLLM side is
  [E084](../../vllm/pr71659-23ead69/README.md) B3.
- Signs it is off or broken: the connector's `E084 stats {...}` log line (in the vLLM process) is
  missing or shows `'stored': 0` while chunks are stored.
- Measured: see vLLM E084; in the merged run the counters read recorded 1,856, stored 1,848,
  failed 0 (fill test log).
- Written by: Claude; outside review by DeepSeek V4.1 Flash and GLM 5.3 before merge.

### E085 RETRIEVE relocks keys below the E033 local-skip floor
- Switch: `LMCACHE_MEOW_RETRIEVE_RELOCK=1` (server).
- Files: `v1/distributed/storage_manager.py`, `v1/multiprocess/modules/lmcache_driven_transfer.py`.
- Problem: with E033 a lookup sent while vLLM still held the prefix returns the read locks of
  those chunks at once. If vLLM's local blocks are evicted before the request is admitted, the
  retrieve starts below that floor, finds the keys unlocked and fails ("Some keys not found during
  retrieve!"); with vLLM's default failure policy the request ends with an internal error.
- Change: the retrieve takes its own read lock on such keys while they are still in L1 and
  releases exactly those keys.
- Measured (2026-12-05, 6 agents × 140,000-token prefixes × 6 rounds = 36 concurrent restores,
  one run per arm): upstream 2 of 36 requests failed (server "keys not found" 4, vLLM retrieve
  errors 4, internal errors 2); with E085 and `kv_load_failure_policy: recompute` 0 of 36, and 0 of
  36 again in the merged run.
- Written by: Claude.
