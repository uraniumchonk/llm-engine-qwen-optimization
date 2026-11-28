# Decode step anatomy

Where the time of one speculative decode step goes for Qwen3.8-27B + DFlash2 (7
speculative tokens, so 8 verified tokens per request per step) on 2× RTX 3090, tensor
parallel 2. Rig and flags: [model README](../README.md#test-rig). Experiment list:
[results](README.md). Method and traps: [measurement skill](../../skills/measurement/SKILL.md).

The model has 64 layers in 16 repeats of (3 GDN `linear_attention` layers + 1
`full_attention` layer); vocabulary 248,320 tokens. Every target layer does two all-reduces (after its output
projection and after the MLP down projection); a step does 139 (target 128, drafter 11).

The sections through "Earlier: vLLM 0.28.0" were measured 2026-11-03 and 2026-11-04
(stable-1; this page's state on 2026-11-07). Hardware of that period: Ryzen 5 5600, GPU
power limit 250 W. The 2026-11-28 section is patch set v2, on the hardware in use since
2026-11-17 (Ryzen 9 5900X, GPU0/1 power limit 300 W). Numbers from the two periods are
not a software comparison.

## One step on vLLM 0.33 with the 2026-11-04 patches (E022)

Measured 2026-11-04, Ryzen 5 5600, GPU power limit 250 W, on the production code of that
day (vLLM 0.33.0 + E003, E005, E006a/b/c, before PCIe IPC all-reduce was switched on), a
test instance, nsys with `--cuda-graph-trace=node`, one prose request of 200 tokens. A GPU
cycle runs from the end of the previous step's drafter lm_head to the end of this step's
drafter lm_head; median of 126 cycles on GPU0.

| Phase | ms | Content |
|---|---|---|
| Prep | 1.82 | kernels 0.20; GPU without work 1.61 (largest gap 1.00 ms, after `_prepare_rope_positions_kernel` and before the first RMSNorm of the target graph; the rest are 50–123 µs gaps between small host-to-device copies) |
| Target, 64 layers | 14.22 | Marlin 9.92, GDN recurrence 1.29, all-reduce 1.21, RMSNorm 0.48, attention 0.38, other 0.30, conv1d 0.19, `in_proj_ba` 0.15, activation 0.15; gaps between kernels 0.04 in total |
| Target lm_head | 1.48 | bf16, 1,271,398,400 B per GPU, 860 GB/s |
| Verify | 0.21 | logits all-gather 0.12 |
| Drafter, 5 layers | 1.37 | Marlin 0.77, bf16 GEMM 0.24, all-reduce 0.11 |
| Drafter lm_head | 1.47 | the drafter reads the target's full lm_head again |
| Cycle | 20.61 | |

- Correction 2026-11-28: the phase total 14.22 ms and the parts Marlin 9.92, GDN recurrence
  1.29, all-reduce 1.21, RMSNorm 0.48, attention 0.38 and gaps 0.04 ms are the 2026-11-04
  table (they sum to 13.32 ms; the table does not itemise the remaining 0.90 ms). The four
  extra names in the cell (other 0.30, conv1d 0.19, `in_proj_ba` 0.15, activation 0.15)
  are not in that table. With the six sourced parts they sum to 14.11 ms.
- One GDN layer is 15 kernels, 224.8 µs; one attention layer is 14 kernels, 215.0 µs.
  A GDN layer opens with small kernels: `in_proj_ba` 3.10, a reduce 4.93, a bf16 copy
  1.38, zeros 1.09, conv1d 3.78 µs.
- The GDN output projection is int4 in 47 layers and bf16 in layer 0 (the quantization
  ignore list).
- The trace inflates the prep phase. Without a profiler the step is 19.75–19.89 ms (E017);
  the traced cycle has 18.94 ms of GPU work. Estimate, not measured: 0.8–0.95 ms of GPU
  idle per step without a profiler (19.75–19.89 minus 18.94, assuming tracing leaves kernel
  durations unchanged).
- Four concurrent prose requests (per step, from CPU NVTX windows, 95 steps): wall 31.45
  ms, Marlin 17.30, bf16 GEMM including lm_head 3.96, all-reduce 3.32, GDN recurrence
  2.56, GPU idle 1.98 ms. The all-reduce 3.32 ms is also the custom-all-reduce row of the
  table below. The other five figures in this sentence are not in the 2026-11-04 table
  this page was checked against.

## CPU side of the same step (E020, E026)

E026 (2026-11-04, Ryzen 5 5600, GPU power limit 250 W) timed the TP rank 0 worker with
in-process timestamps and no profiler, on the production code plus PCIe IPC all-reduce,
CPU governor `performance`. Medians over 1,500 steps (1 request) and 465 steps (4
requests); rank 1 is within 30 µs of rank 0 on every segment. The CPU in that measurement
is a 6-core / 12-thread desktop part. The rig since 2026-11-17 is a Ryzen 9 5900X.

| Segment | 1 request, µs | 4 requests, µs |
|---|---|---|
| Wait inside FlashInfer `seq_lens.cpu()` (target metadata build) | 16,381.4 | 27,105.0 |
| FlashInfer metadata after the wait | 445.3 | 585.7 |
| Embedding inputs | 247.7 | 303.9 |
| Model inputs | 59.6 | 68.1 |
| CUDA graph launch call | 57.9 | 74.4 |
| After the wait to end of graph launch, total | 816.3 | 1,036.4 |
| GPU clock: post-drafter event to pre-replay event | 875.5 | 1,100.8 |
| Engine step on the CPU clock | 19,410.2 | 30,494.1 |

- The worker enters the next `execute_model` while the GPU still runs the previous target
  and drafter. Work before the `seq_lens.cpu()` wait overlaps GPU execution; the 816 µs
  after it is on the critical path.
- The graph launch call is 58 µs without a profiler, 954 µs under nsys node tracing (E020)
  and 871 µs under the torch profiler (E020). Profilers move time into the launch.
- The torch profiler (E020, 50 cycles) attributes, per cycle and inflated by profiling:
  graph replay 949 µs, FlashInfer metadata `build` 817 µs (of which
  `_compute_flashinfer_kv_metadata` 238 µs and `fast_plan_decode` 196 µs),
  `prepare_inputs_embeds` 260 µs, `Tensor.cpu` 227 µs, `pin_memory` 79 µs. Use the
  proportions; take absolute values from the unprofiled table above.
- Other CPU load on the machine lengthens the step: 19.9 → 22.5 ms in one run with
  competing jobs (E021). During decode the two TP workers and the engine core each keep
  about one thread busy on that 6-core CPU.

## All-reduce and Marlin (E022, 2026-11-04)

Same capture and hardware as the one-step section above (Ryzen 5 5600, GPU power limit
250 W). GPU0 and GPU1 sit behind one PCIe switch (`nvidia-smi topo` PXB), PCIe gen4 x16,
P2P OK.
All-reduce kernels of the two GPUs are paired by order; the table takes the shorter of
the two durations (the later-arriving GPU's), which removes waiting for the other GPU.

| | custom all-reduce (`cross_device_reduce_1stage`) | FlashInfer PCIe IPC (`ipc_tp2_remote_push_kernel`) |
|---|---|---|
| 1 request, 80 KB per call | 8.19 µs (p10 8.06, p90 8.35) | 3.30 µs (p10 3.04, p90 4.86) |
| 4 requests, 320 KB per call | 19.36 µs | 13.28 µs |
| Two-point fit | 22.0 GB/s, intercept 4.5 µs | 24.6 GB/s, intercept about 0 |
| Start skew / end difference, 1 request, medians | 0.92 / 0.10 µs | 2.82 / 2.63 µs |
| All-reduce per step on GPU0, 1 / 4 requests | 1.34 / 3.32 ms | 1.05 / 2.62 ms |
| GPU cycle median, 1 request | 20.61 ms | 20.18 ms |

Without nsys the PCIe IPC step is 19.32–19.52 ms against 19.75–19.93 ms (E017).

Marlin W4A16 per matrix and GPU (weight bytes from the safetensors headers, including
scales and zero points, group size 32):

| Matrix | MB | 1 request (M=8), µs | GB/s | 4 requests (M=32), µs | GB/s | TFLOPS |
|---|---|---|---|---|---|---|
| GDN qkvz | 24.2 | 34.6 | 700 | 56.3 | 430 | 47.7 |
| GDN out | 9.09 | 18.1 | 503 | 26.7 | 341 | 37.7 |
| MLP gate_up | 51.5 | 68.2 | 756 | 105.9 | 486 | 53.9 |
| MLP down | 25.8 | 35.5 | 727 | 62.4 | 414 | 45.7 |
| Attention qkv + gate | 21.2 | 30.9 | 686 | 51.6 | 411 | 45.5 |
| Attention o | 9.09 | 16.2 | 562 | 27.2 | 334 | 37.0 |

- At 4 requests each Marlin call takes 47–76% longer than at 1 request with the same
  weights (ratios of the µs columns above).
- Under load (nvidia-smi every 200 ms): SM clock median 1,575 MHz (GPU0) and 1,545 MHz
  (GPU1), memory 9,501 MHz, power median 249 W against the 250 W limit, throttle reason
  0x4 (software power cap).
- Estimate, not measured: the RTX 3090 datasheet gives 71 TFLOPS dense FP16/BF16 tensor
  with FP32 accumulate at 1,695 MHz, 65.3 TFLOPS scaled to 1,560 MHz; the 4-request Marlin
  calls reach 37.0–53.9 TFLOPS.

## One step on patch set v2 (E054, 2026-11-28)

Measured 2026-11-28. Hardware of this period, in use since 2026-11-17: Ryzen 9 5900X,
GPU0/1 power limit 300 W. CPU governor `schedutil`. Test instance, no LMCache, nsys with
`--cuda-graph-trace=node`. One request, steps that verify 8 positions. Short: prose, 200
tokens. Long: 200 tokens on a cached prompt of 64,421 tokens. The v2 arm has E042–E047,
E052, E053 and upstream `VLLM_GDN_DECODE_KERNEL=triton`. The other arm is the same tree
with those switches off (the v1 switch set).

Wall clock of the step under nsys: v1 short 19.10 ms, v2 short 15.95 ms, v1 long 21.99 ms,
v2 long 17.79 ms. The class times below are microseconds per step on GPU0. Column order is
the record's: v1 short, v2 short, v1 long, v2 long. The class `wall` row is not the same
figure as the wall clock in the previous sentence.

| Class | v1 short | v2 short | v1 long | v2 long | v2 short / its wall |
|---|---|---|---|---|---|
| wall | 19,212.6 | 15,858.5 | 22,093.5 | 18,036.4 | |
| marlin (int4 GEMM) | 10,302.4 | 10,322.4 | 10,285.2 | 10,352.0 | 65.1% |
| lm_head bf16 | 2,890.2 | 1,446.2 | 2,882.4 | 1,433.7 | 9.1% |
| all-reduce | 1,043.2 | 838.3 | 884.9 | 873.8 | 5.3% |
| GDN recurrence | 1,172.2 | 720.7 | 1,163.4 | 728.1 | 4.5% |
| RMSNorm | 505.1 | 501.8 | 502.7 | 500.4 | 3.2% |
| target attention | 317.8 | 332.4 | 2,252.7 | 2,383.6 | 2.1% |
| idle | 1,460.1 | 284.2 | 2,014.6 | 277.0 | 1.8% |
| bf16 GEMM | 279.0 | 281.6 | 286.6 | 293.0 | 1.8% |
| activation | 145.0 | 243.2 | 146.2 | 244.1 | 1.5% |
| `in_proj_ba` | 137.3 | 214.0 | 136.8 | 211.8 | 1.3% |
| conv1d | 171.1 | 176.6 | 169.6 | 176.3 | 1.1% |
| other | 351.4 | 149.4 | 349.2 | 150.0 | 0.9% |
| KV write | 129.7 | 134.4 | 129.5 | 134.4 | 0.8% |
| all-gather | 132.3 | 131.7 | 133.4 | 131.9 | 0.8% |
| copy / elementwise | 129.8 | 70.9 | 128.7 | 70.5 | 0.4% |
| drafter attention | 68.0 | 32.6 | 657.6 | 94.2 | 0.2% |
| sampling | 29.8 | 30.3 | 30.4 | 31.2 | 0.2% |
| rotary | 5.4 | 5.6 | 5.4 | 5.5 | 0.0% |

The last column is each v2-short class divided by the v2-short wall 15,858.5 µs, rounded
to 0.1 percentage point. The class listing for that step prints the same shares, and prints
idle as 1.8%. The 17 class rows other than `wall` and rotary are the run record's class
table. Those 17 v2-short times sum to 15,910.7 µs, 52.2 µs above the class wall. Rotary is
in the class listing and not in that table: with it, the v2-short classes sum to 15,916.3 µs,
57.8 µs above the wall. The percentages are not a partition.

Weight reads. The record's reading: with every switch on, 74% of the step is weight
reading (int4 GEMMs 10.3 ms, including the drafter and its lm_head, plus the target
lm_head 1.45 ms). Arithmetic on the short v2 column: 10,322.4 + 1,446.2 = 11,768.6 µs,
11,768.6 / 15,858.5 = 74.2%. The same sum on the long v2 column is
(10,352.0 + 1,433.7) / 18,036.4 = 65.3%. The 74% figure is the short prompt. On the long
prompt the next class is target attention, 2,383.6 / 18,036.4 = 13.2%.

- The v2 marlin class includes the drafter lm_head in NVFP4. In the median-step kernel list
  that call is 420.32 µs (short) and 420.61 µs (long). The run record rounds the short call
  to 420.3 µs, and gives the rest of that median step as 9,953 µs of Marlin against 10,356 µs
  on the v1 arm. That pair is the record's aggregate of the median step, not the class row
  minus 420.32 µs.
- bf16 lm_head calls per step: v2 short 0.99 and v2 long 0.98 (the target call); v1 short
  and v1 long 1.99 (target plus drafter). The run record describes these as one call and two
  calls.
- GPU idle: 1,460.1 → 284.2 µs (short), 2,014.6 → 277.0 µs (long).
- All-reduce calls per step: 139.22, 139.02, 138.66, 138.66 (same column order). The run
  record rounds these to 139. Per-call median 5.76 / 5.95 / 5.41 / 6.08 µs, p10
  2.14 / 2.66 / 2.14 / 2.37 µs, p90 9.82 / 9.38 / 9.98 / 10.21 µs. The step totals on the v2
  arm are 838.3 µs (short) and 873.8 µs (long); the run record rounds those to 0.84 ms and
  0.87 ms.
- RMSNorm calls per step: 167.17, 166.87, 166.51, 166.42. The run record rounds these to 167.
- Target attention calls per step: 35.80, 35.74, 35.67, 35.66. The run record counts 16
  target layers. At the long prompt the class totals are 2,252.7 and 2,383.6 µs per step
  (63.15 and 66.85 µs per call). Dividing those totals by 16 is 141–149 µs per layer, which
  is the figure the run record calls measured. The record's arithmetic floor, not measured
  in the engine: a 67 MB read per layer is 75 µs; 8 positions × 12 query heads against 2 KV
  heads is 6.45 GFLOP per layer, 99 µs at 65 TFLOPS.
- The `in_proj_ba` class does not hold the same kernels on the two arms (E006a's one kernel
  on the v1 arm, E043's two on the v2 arm): 47.67 calls per step against 95.30 on the
  short prompt, and 47.49 against 94.50 on the long prompt. It is not a before/after for E043.

## Earlier: vLLM 0.28.0 production (EXP-0, E002)

Measured 2026-11-03, Ryzen 5 5600, GPU power limit 250 W, on vLLM 0.28.0 in production
(FlashInfer for target and drafter, fp8 KV, LMCache connected), one request, temperature 0.

| Prompt type | Tokens per step | Acceptance | Step, ms | tok/s |
|---|---|---|---|---|
| code | 6.51 | 78.7% | 27.3–27.8 | 233–238 |
| numeric | 5.44 | 63.5% | 27.7–28.3 | 190–195 |
| mixed | 3.07 | 29.5% | 27.7–28.0 | 110 |
| prose | 1.43 | 6.1% | 27.4–27.8 | 52 |

- Without speculative decoding the step is 14.2 ms with the GPU busy 98.5% of it.
  Concurrency: spec 27.6 (1 request) → 28.9 (2) → 35.6 ms (4); no spec 14.2 → 16.8 ms (4).
- The 13.4 ms the spec step adds: GPU idle about 7.3 ms (the drafter's FlashInfer metadata
  build calls `seq_lens.to("cpu")`, an implicit device-to-host sync, and each of 15 KV
  cache groups rebuilt its metadata), drafter GPU 2.7 ms (1.41 ms of it a second read of
  the full bf16 lm_head), and verify-only kernel time about 3.5 ms.
- py-spy on the TP0 worker (one request): 67.3% of samples in the drafter's
  `seq_lens_cpu` read, 14.7% in GDN metadata builds for 10 groups, 6.9% in the rest of
  `execute_model`. The engine core spends 98.8% waiting for workers; the API server
  main thread is 99% idle.

nsys kernel time per step on GPU0 (kernel durations are reliable under tracing):

| Kernel | Target segment, ms | Drafter segment, ms | No spec, ms |
|---|---|---|---|
| Marlin W4A16 | 9.82 | 0.59 | 9.73 |
| custom all-reduce | 2.20 | 0.73 | 0.96 |
| `in_proj_a/b` bf16 GEMM | 1.67 | — | 0.27 |
| lm_head bf16 GEMM | 1.53 | 1.41 | 1.43 |
| GDN recurrence | 0.73 | — | 0.25 |
| elementwise | 0.57 | — | 0.08 |
| attention | 0.29 | 0.06 | 0.23 |
| logits all-gather | 0.17 | — | 0.04 |
| GPU busy, union | 17.6 | 2.7 | 14.07 |

- Marlin at M=8 costs the same as at M=1 (9.82 vs 9.73 ms, about 77% of memory
  bandwidth): verifying 8 tokens is close to free in the big GEMMs.
- `in_proj_a/b` (bf16, [48, 5120], left unquantized) at M=8 lands on a cutlass WMMA 16×16
  kernel with a grid of 4 CTAs, 34 µs per call; at M=1 a gemv + split-K pair takes 5.6 µs.
  E006 targets this; E002 counts it as +1,393.2 µs net per step.
- At 4 requests (32 verify tokens) the target segment is 25.1 ms busy, Marlin 14.7 ms of
  it, all-reduce 3.8, GDN 1.75, lm_head 1.45 ms; `in_proj_a/b` moves to a faster kernel
  (0.44 ms).
- nsys node tracing lengthened this spec step from 27.6 to 35.7 ms (`cudaGraphLaunch`
  about 3.6 ms per call) and the no-spec step only from 14.2 to 14.3 ms.
