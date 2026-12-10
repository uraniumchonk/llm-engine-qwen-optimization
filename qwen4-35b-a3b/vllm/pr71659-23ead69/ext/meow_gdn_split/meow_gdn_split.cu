/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * E105f: GDN multi-token verify (decode with drafts) for SM80/SM86,
 * with the V rows of each (request, value head) split over SplitV CTAs.
 *
 * Derived from csrc/gdn/fused_gdn_decode_kernel.cu (fp32 state only). On SM86 that kernel runs one
 * 256-thread CTA per (request, value head), 16 CTAs at one request on this model, and each CTA walks
 * the 4 chunks of 32 V rows in turn, each chunk with the whole per-token loop: the V split it has
 * for SM90 needs thread-block clusters for the gated RMSNorm over V. Here the CTAs of one head
 * meet through a global counter instead: each CTA writes its pre-norm bf16 outputs to `out`, and
 * the last one to finish reads the whole head back and runs the original epilogue.
 *
 * The per-row recurrence and the epilogue are the original code, so every state slot and every
 * output matches the original kernel bit for bit (same compile flags: --use_fast_math).
 *
 * Optional skip [>= tokens] bool (VLLM_MEOW_DCUT_GDN): a row with skip set writes zeros and leaves
 * the recurrent state alone, as E105b's Triton meow_gdn_skip kernel does.
 *
 * Built by build.py (this folder) into
 * vllm/model_executor/layers/mamba/gdn/_meow_gdn_split.so; used by meow_gdn_split.py behind
 * VLLM_MEOW_GDN_SPLIT=1.
 */

#include <cstdint>
#include <string>

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/library.h>

namespace meow_gdn {

constexpr int kDimK = 128;
constexpr int kDimV = 128;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunkV = 32;
constexpr int kNumChunks = kDimV / kChunkV;
constexpr int kRowsPerWarp = kChunkV / kWarps;
constexpr int kMaxMtpTokens = 16;
constexpr int kTokenPasses = (kMaxMtpTokens + kWarps - 1) / kWarps;
constexpr int kMaxCounters = 4096;

constexpr int kDtBiasFloat32 = 0;
constexpr int kDtBiasBFloat16 = 1;
constexpr int kDtBiasFloat16 = 2;

struct Strides {
  int64_t mixed_row;
  int64_t a_row;
  int64_t b_row;
  int64_t gate_row;
  int64_t state_slot;
};

struct alignas(16) TokenSmem {
  float q[kDimK];
  float k[kDimK];
  __nv_bfloat16 v[kDimV];
  __nv_bfloat16 out[kDimV];
  float decay;
  float beta;
  float sum_square;
  int skip;
};

// One arrival counter per (request, value head); the last CTA resets it to 0.
__device__ unsigned int g_arrivals[kMaxCounters];

__device__ __forceinline__ void cp_async_16b(float* smem_ptr, const float* gmem_ptr) {
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

template <int ChunkV, int DimK, int Stages>
__device__ __forceinline__ void copy_state_chunk(float* shared_state, const float* state, int chunk,
                                                 int thread, int threads) {
  constexpr int kElementsPerCopy = 4;
  constexpr int kCopiesPerChunk = ChunkV * DimK / kElementsPerCopy;
  const int stage = chunk % Stages;
  for (int copy = thread; copy < kCopiesPerChunk; copy += threads) {
    const int element = copy * kElementsPerCopy;
    cp_async_16b(shared_state + stage * ChunkV * DimK + element, state + chunk * ChunkV * DimK + element);
  }
  cp_async_commit();
}

__device__ __forceinline__ float sigmoid_fast(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float silu_fast(float x) { return x * sigmoid_fast(x); }

__device__ __forceinline__ float softplus_fast(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

__device__ __forceinline__ float load_dt_bias(const void* dt_bias, int head, int dt_bias_type) {
  if (dt_bias_type == kDtBiasBFloat16) {
    return __bfloat162float(static_cast<const __nv_bfloat16*>(dt_bias)[head]);
  }
  if (dt_bias_type == kDtBiasFloat16) {
    return __half2float(static_cast<const __half*>(dt_bias)[head]);
  }
  return static_cast<const float*>(dt_bias)[head];
}

__device__ __forceinline__ float warp_reduce_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_xor_sync(0xffffffffu, value, offset);
  }
  return value;
}

struct Sum2 {
  float x;
  float y;
};

__device__ __forceinline__ Sum2 warp_reduce_sum_pair(float x, float y) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    x += __shfl_xor_sync(0xffffffffu, x, offset);
    y += __shfl_xor_sync(0xffffffffu, y, offset);
  }
  return {x, y};
}

template <int ValueHeadsPerKeyHead, bool SigmoidGate, int SplitV, bool HasSkip>
__global__ __launch_bounds__(kThreads, 2) void gdn_mtp_split_kernel(
    const __nv_bfloat16* __restrict__ mixed_qkv, const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b, const float* __restrict__ a_log, const void* __restrict__ dt_bias,
    const int* __restrict__ state_indices, const int* __restrict__ cu_seqlens,
    const int* __restrict__ num_accepted_tokens, float* __restrict__ state,
    const __nv_bfloat16* __restrict__ output_gate, const void* __restrict__ norm_weight, __nv_bfloat16* out,
    const bool* __restrict__ skip, int H, int HV, int state_indices_width, int dt_bias_type,
    bool norm_weight_is_bf16, float scale, float norm_eps, Strides strides) {
  constexpr int kChunksPerCta = kNumChunks / SplitV;
  constexpr int kSliceV = kDimV / SplitV;
  const int request = blockIdx.x;
  const int value_head = blockIdx.y;
  const int split_rank = SplitV == 1 ? 0 : static_cast<int>(blockIdx.z);
  const int first_chunk = split_rank * kChunksPerCta;
  const int slice_begin = split_rank * kSliceV;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bos = cu_seqlens[request];
  const int eos = cu_seqlens[request + 1];
  const int num_tokens = eos - bos;
  if (num_tokens <= 0) {
    return;
  }

  const int accepted = num_accepted_tokens[request];
  const int source_slot = accepted > 0 && accepted <= state_indices_width
                              ? state_indices[request * state_indices_width + accepted - 1]
                              : 0;
  if (source_slot <= 0 || num_tokens > state_indices_width) {
    // Same for every CTA of this head: none of them touches the arrival counter.
    for (int linear = tid; linear < num_tokens * kSliceV; linear += kThreads) {
      const int token = bos + linear / kSliceV;
      const int value = slice_begin + linear % kSliceV;
      const int64_t out_offset = (static_cast<int64_t>(token) * HV + value_head) * kDimV + value;
      out[out_offset] = __float2bfloat16(0.0f);
    }
    return;
  }

  const int key_head = value_head / ValueHeadsPerKeyHead;
  __shared__ float shared_state[2][kChunkV][kDimK];
  __shared__ int is_last;
  extern __shared__ TokenSmem tokens[];

  float* source_state = state + static_cast<int64_t>(source_slot) * strides.state_slot +
                        value_head * kDimV * kDimK;
  copy_state_chunk<kChunkV, kDimK, 2>(&shared_state[0][0][0], source_state, first_chunk, tid, kThreads);

#pragma unroll
  for (int pass = 0, t = warp; pass < kTokenPasses && t < num_tokens; ++pass, t += kWarps) {
    const int token = bos + t;
    const int64_t mixed_base = static_cast<int64_t>(token) * strides.mixed_row;
    float q_values[4];
    float k_values[4];
    float q_square = 0.0f;
    float k_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      q_values[i] = __bfloat162float(mixed_qkv[mixed_base + key_head * kDimK + dim]);
      k_values[i] = __bfloat162float(mixed_qkv[mixed_base + H * kDimK + key_head * kDimK + dim]);
      tokens[t].v[dim] = mixed_qkv[mixed_base + 2 * H * kDimK + value_head * kDimV + dim];
      q_square += q_values[i] * q_values[i];
      k_square += k_values[i] * k_values[i];
    }
    const Sum2 qk_sums = warp_reduce_sum_pair(q_square, k_square);
    const float q_scale = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.x + 1.0e-6f) * scale : 0.0f, 0);
    const float k_scale = __shfl_sync(0xffffffffu, lane == 0 ? rsqrtf(qk_sums.y + 1.0e-6f) : 0.0f, 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int dim = lane + i * 32;
      tokens[t].q[dim] = q_values[i] * q_scale;
      tokens[t].k[dim] = k_values[i] * k_scale;
    }
    if (lane == 0) {
      const float a_value = __bfloat162float(a[static_cast<int64_t>(token) * strides.a_row + value_head]);
      const float b_value = __bfloat162float(b[static_cast<int64_t>(token) * strides.b_row + value_head]);
      const float g =
          -__expf(a_log[value_head]) * softplus_fast(a_value + load_dt_bias(dt_bias, value_head, dt_bias_type));
      tokens[t].decay = __expf(g);
      tokens[t].beta = sigmoid_fast(b_value);
      tokens[t].skip = HasSkip ? static_cast<int>(skip[token]) : 0;
    }
  }
  __syncthreads();

  const int k_base = lane * 4;
  int rows[kRowsPerWarp];
#pragma unroll
  for (int row = 0; row < kRowsPerWarp; ++row) {
    rows[row] = warp + row * kWarps;
  }

#pragma unroll
  for (int cta_chunk = 0; cta_chunk < kChunksPerCta; ++cta_chunk) {
    const int chunk = first_chunk + cta_chunk;
    cp_async_wait_all();
    __syncthreads();
    if (cta_chunk + 1 < kChunksPerCta) {
      copy_state_chunk<kChunkV, kDimK, 2>(&shared_state[0][0][0], source_state, chunk + 1, tid, kThreads);
    }

    float h[kRowsPerWarp][4];
#pragma unroll
    for (int row = 0; row < kRowsPerWarp; ++row) {
      const float4 state_value = *reinterpret_cast<const float4*>(&shared_state[chunk & 1][rows[row]][k_base]);
      h[row][0] = state_value.x;
      h[row][1] = state_value.y;
      h[row][2] = state_value.z;
      h[row][3] = state_value.w;
    }

    for (int t = 0; t < num_tokens; ++t) {
      if constexpr (HasSkip) {
        if (tokens[t].skip) {
          // past the verify cutoff: nothing reads this row; zero it, no update, no store
          if (lane == 0) {
#pragma unroll
            for (int row = 0; row < kRowsPerWarp; ++row) {
              tokens[t].out[chunk * kChunkV + rows[row]] = __float2bfloat16(0.0f);
            }
          }
          continue;
        }
      }
      const float4 q4 = *reinterpret_cast<const float4*>(&tokens[t].q[k_base]);
      const float4 k4 = *reinterpret_cast<const float4*>(&tokens[t].k[k_base]);
      const float q_values[4] = {q4.x, q4.y, q4.z, q4.w};
      const float k_values[4] = {k4.x, k4.y, k4.z, k4.w};

      float dot_hk[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int row = 0; row < kRowsPerWarp; ++row) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[row][i] *= tokens[t].decay;
          dot_hk[row] += h[row][i] * k_values[i];
        }
      }
      const Sum2 dot_hk_01 = warp_reduce_sum_pair(dot_hk[0], dot_hk[1]);
      const Sum2 dot_hk_23 = warp_reduce_sum_pair(dot_hk[2], dot_hk[3]);
      const float reduced_hk[kRowsPerWarp] = {dot_hk_01.x, dot_hk_01.y, dot_hk_23.x, dot_hk_23.y};

      float dot_hq[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int row = 0; row < kRowsPerWarp; ++row) {
        const int value = chunk * kChunkV + rows[row];
        const float delta = (__bfloat162float(tokens[t].v[value]) - reduced_hk[row]) * tokens[t].beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          h[row][i] += k_values[i] * delta;
          dot_hq[row] += h[row][i] * q_values[i];
        }
      }
      const Sum2 dot_hq_01 = warp_reduce_sum_pair(dot_hq[0], dot_hq[1]);
      const Sum2 dot_hq_23 = warp_reduce_sum_pair(dot_hq[2], dot_hq[3]);
      if (lane == 0) {
        tokens[t].out[chunk * kChunkV + rows[0]] = __float2bfloat16(dot_hq_01.x);
        tokens[t].out[chunk * kChunkV + rows[1]] = __float2bfloat16(dot_hq_01.y);
        tokens[t].out[chunk * kChunkV + rows[2]] = __float2bfloat16(dot_hq_23.x);
        tokens[t].out[chunk * kChunkV + rows[3]] = __float2bfloat16(dot_hq_23.y);
      }

      const int destination_slot = state_indices[request * state_indices_width + t];
      if (destination_slot > 0) {
        float* destination_state =
            state + static_cast<int64_t>(destination_slot) * strides.state_slot + value_head * kDimV * kDimK;
#pragma unroll
        for (int row = 0; row < kRowsPerWarp; ++row) {
          const int value = chunk * kChunkV + rows[row];
          *reinterpret_cast<float4*>(destination_state + value * kDimK + k_base) =
              make_float4(h[row][0], h[row][1], h[row][2], h[row][3]);
        }
      }
    }
  }
  __syncthreads();

  if constexpr (SplitV > 1) {
    // Hand the pre-norm slice over through `out`; the last CTA of the head normalizes all of it.
    for (int linear = tid; linear < num_tokens * kSliceV; linear += kThreads) {
      const int t = linear / kSliceV;
      const int value = slice_begin + linear % kSliceV;
      const int64_t out_offset = (static_cast<int64_t>(bos + t) * HV + value_head) * kDimV + value;
      out[out_offset] = tokens[t].out[value];
    }
    __threadfence();
    __syncthreads();
    unsigned int* arrivals = &g_arrivals[request * HV + value_head];
    if (tid == 0) {
      is_last = atomicAdd(arrivals, 1u) == static_cast<unsigned int>(SplitV - 1);
    }
    __syncthreads();
    if (!is_last) {
      return;
    }
    __threadfence();
    for (int linear = tid; linear < num_tokens * kDimV; linear += kThreads) {
      const int t = linear / kDimV;
      const int value = linear % kDimV;
      if (value < slice_begin || value >= slice_begin + kSliceV) {
        const int64_t out_offset = (static_cast<int64_t>(bos + t) * HV + value_head) * kDimV + value;
        tokens[t].out[value] = __ldcg(&out[out_offset]);
      }
    }
    if (tid == 0) {
      *arrivals = 0u;
    }
    __syncthreads();
  }

  // The original SplitV == 1 epilogue, over all 128 values of the head.
  constexpr int kValuesPerLane = kDimV / 32;
  const auto write_token = [&](int t, float sum_square) {
    const float rstd = rsqrtf(sum_square / static_cast<float>(kDimV) + norm_eps);
    const int token = bos + t;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      const int value = lane + i * 32;
      const float output_value = __bfloat162float(tokens[t].out[value]);
      const float gate_input =
          __bfloat162float(output_gate[static_cast<int64_t>(token) * strides.gate_row + value_head * kDimV + value]);
      const float gate = SigmoidGate ? sigmoid_fast(gate_input) : silu_fast(gate_input);
      const float weight = norm_weight_is_bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(norm_weight)[value])
                                               : static_cast<const float*>(norm_weight)[value];
      const int64_t out_offset = (static_cast<int64_t>(token) * HV + value_head) * kDimV + value;
      out[out_offset] = __float2bfloat16(output_value * rstd * weight * gate);
    }
  };

#pragma unroll
  for (int pass = 0, t = warp; pass < kTokenPasses && t < num_tokens; ++pass, t += kWarps) {
    float sum_square = 0.0f;
#pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
      const float value = __bfloat162float(tokens[t].out[lane + i * 32]);
      sum_square += value * value;
    }
    sum_square = warp_reduce_sum(sum_square);
    write_token(t, sum_square);
  }
}

// The one-wave rule of the original's choose_split_v, for SM80/SM86 (2 CTAs per SM while they fit).
int choose_split_v(int num_blocks, int cta_smem_bytes, int device) {
  static int cached_device = -1, sm_smem_bytes = 0, num_sms = 0;
  if (cached_device != device) {
    cudaDeviceGetAttribute(&sm_smem_bytes, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
    cached_device = device;
  }
  const int ctas_per_sm = 2 * cta_smem_bytes <= sm_smem_bytes ? 2 : 1;
  for (const int split : {4, 2}) {
    if (num_blocks * split <= ctas_per_sm * num_sms) {
      return split;
    }
  }
  return 1;
}

template <bool SigmoidGate, int SplitV, bool HasSkip>
cudaError_t launch(dim3 grid, cudaStream_t stream, int token_smem_bytes, const __nv_bfloat16* mixed_qkv,
                   const __nv_bfloat16* a, const __nv_bfloat16* b, const float* a_log, const void* dt_bias,
                   const int* state_indices, const int* cu_seqlens, const int* num_accepted_tokens, float* state,
                   const __nv_bfloat16* output_gate, const void* norm_weight, __nv_bfloat16* out, const bool* skip,
                   int H, int HV, int width, int dt_bias_type, bool norm_weight_is_bf16, float scale, float norm_eps,
                   Strides strides) {
  const auto kernel = gdn_mtp_split_kernel<2, SigmoidGate, SplitV, HasSkip>;
  static bool attribute_set = false;
  if (!attribute_set) {
    const cudaError_t error = cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   kMaxMtpTokens * sizeof(TokenSmem));
    if (error != cudaSuccess) {
      return error;
    }
    attribute_set = true;
  }
  kernel<<<grid, kThreads, token_smem_bytes, stream>>>(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                                                       num_accepted_tokens, state, output_gate, norm_weight, out, skip,
                                                       H, HV, width, dt_bias_type, norm_weight_is_bf16, scale,
                                                       norm_eps, strides);
  return cudaGetLastError();
}

void mtp_split(const at::Tensor& mixed_qkv, const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
               const at::Tensor& dt_bias, const at::Tensor& state_indices, const at::Tensor& cu_seqlens,
               const at::Tensor& num_accepted_tokens, at::Tensor& state, const at::Tensor& output_gate,
               const at::Tensor& norm_weight, at::Tensor& out, double scale, double norm_eps,
               const std::string& output_gate_activation, const c10::optional<at::Tensor>& skip, int64_t split_v) {
  using at::ScalarType;
  TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.scalar_type() == ScalarType::BFloat16, "mixed_qkv: CUDA bf16");
  TORCH_CHECK(a.scalar_type() == ScalarType::BFloat16 && b.scalar_type() == ScalarType::BFloat16, "a, b: bf16");
  TORCH_CHECK(a_log.scalar_type() == ScalarType::Float, "A_log: fp32");
  const auto dt_type = dt_bias.scalar_type();
  TORCH_CHECK(dt_type == ScalarType::Float || dt_type == ScalarType::BFloat16 || dt_type == ScalarType::Half,
              "dt_bias: fp32, bf16 or fp16");
  TORCH_CHECK(state_indices.scalar_type() == ScalarType::Int && cu_seqlens.scalar_type() == ScalarType::Int &&
                  num_accepted_tokens.scalar_type() == ScalarType::Int,
              "state_indices, cu_seqlens, num_accepted_tokens: int32");
  TORCH_CHECK(state.scalar_type() == ScalarType::Float, "state: fp32 only (meow_gdn_split)");
  TORCH_CHECK(output_gate.scalar_type() == ScalarType::BFloat16 && out.scalar_type() == ScalarType::BFloat16,
              "output_gate, out: bf16");
  TORCH_CHECK(norm_weight.scalar_type() == ScalarType::Float || norm_weight.scalar_type() == ScalarType::BFloat16,
              "norm_weight: fp32 or bf16");
  TORCH_CHECK(output_gate_activation == "silu" || output_gate_activation == "sigmoid", "gate activation");
  TORCH_CHECK(mixed_qkv.dim() == 2, "mixed_qkv: [L, 2 * H * 128 + HV * 128]");
  const int num_tokens = static_cast<int>(mixed_qkv.size(0));
  TORCH_CHECK(num_tokens > 0, "at least one token");
  TORCH_CHECK(state.dim() == 4 && state.size(2) == kDimV && state.size(3) == kDimK, "state: [slots, HV, 128, 128]");
  const int HV = static_cast<int>(state.size(1));
  const int64_t key_width = mixed_qkv.size(1) - static_cast<int64_t>(HV) * kDimV;
  TORCH_CHECK(key_width > 0 && key_width % (2 * kDimK) == 0, "mixed_qkv width");
  const int H = static_cast<int>(key_width / (2 * kDimK));
  TORCH_CHECK(HV == 2 * H, "meow_gdn_split is built for HV / H = 2");
  TORCH_CHECK(state_indices.dim() == 2 && state_indices.size(0) > 0 && state_indices.size(1) > 0 &&
                  state_indices.size(1) <= kMaxMtpTokens,
              "state_indices: [N, S], 1 <= S <= 16");
  const int num_requests = static_cast<int>(state_indices.size(0));
  TORCH_CHECK(cu_seqlens.dim() == 1 && cu_seqlens.numel() == num_requests + 1, "cu_seqlens: N + 1");
  TORCH_CHECK(num_accepted_tokens.dim() == 1 && num_accepted_tokens.numel() == num_requests, "num_accepted: N");
  TORCH_CHECK(a.dim() == 2 && a.size(0) == num_tokens && a.size(1) == HV, "a: [L, HV]");
  TORCH_CHECK(b.dim() == 2 && b.size(0) == num_tokens && b.size(1) == HV, "b: [L, HV]");
  TORCH_CHECK(a_log.is_contiguous() && a_log.numel() == HV, "A_log: HV contiguous");
  TORCH_CHECK(dt_bias.is_contiguous() && dt_bias.numel() == HV, "dt_bias: HV contiguous");
  TORCH_CHECK(state_indices.is_contiguous() && cu_seqlens.is_contiguous() && num_accepted_tokens.is_contiguous(),
              "metadata contiguous");
  TORCH_CHECK(output_gate.dim() == 3 && output_gate.size(0) == num_tokens && output_gate.size(1) == HV &&
                  output_gate.size(2) == kDimV,
              "output_gate: [L, HV, 128]");
  TORCH_CHECK(norm_weight.is_contiguous() && norm_weight.numel() == kDimV, "norm_weight: 128");
  TORCH_CHECK(out.dim() == 3 && out.size(0) == num_tokens && out.size(1) == HV && out.size(2) == kDimV,
              "out: [L, HV, 128]");
  TORCH_CHECK(mixed_qkv.stride(1) == 1 && a.stride(1) == 1 && b.stride(1) == 1, "inner strides");
  TORCH_CHECK(state.stride(0) >= HV * kDimV * kDimK && state.stride(1) == kDimV * kDimK && state.stride(2) == kDimK &&
                  state.stride(3) == 1,
              "state slot contents contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0 && state.stride(0) % 4 == 0,
              "state slots 16-byte aligned");
  TORCH_CHECK(output_gate.stride(2) == 1 && output_gate.stride(1) == kDimV, "output_gate rows");
  TORCH_CHECK(out.is_contiguous(), "out contiguous");
  const bool* skip_ptr = nullptr;
  if (skip.has_value()) {
    TORCH_CHECK(skip->is_cuda() && skip->scalar_type() == ScalarType::Bool && skip->dim() == 1 &&
                    skip->size(0) >= num_tokens && skip->is_contiguous(),
                "skip: bool [>= L]");
    skip_ptr = skip->data_ptr<bool>();
  }

  const c10::cuda::CUDAGuard device_guard(mixed_qkv.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int width = static_cast<int>(state_indices.size(1));
  const int token_smem_bytes = width * static_cast<int>(sizeof(TokenSmem));
  constexpr int kStateSmemBytes = 2 * kChunkV * kDimK * sizeof(float);
  int split = static_cast<int>(split_v);
  if (split == 0) {
    split = choose_split_v(num_requests * HV, kStateSmemBytes + token_smem_bytes, mixed_qkv.get_device());
  }
  TORCH_CHECK(split == 1 || split == 2 || split == 4, "split_v: 0 (auto), 1, 2 or 4");
  if (num_requests * HV > kMaxCounters) {
    split = 1;
  }
  const Strides strides{mixed_qkv.stride(0), a.stride(0), b.stride(0), output_gate.stride(0), state.stride(0)};
  const int dt_bias_type = dt_type == ScalarType::Float
                               ? kDtBiasFloat32
                               : (dt_type == ScalarType::BFloat16 ? kDtBiasBFloat16 : kDtBiasFloat16);
  const dim3 grid(num_requests, HV, split);
  const bool sigmoid = output_gate_activation == "sigmoid";
  const bool has_skip = skip_ptr != nullptr;
  const bool nw_bf16 = norm_weight.scalar_type() == ScalarType::BFloat16;
  const auto* qkv = static_cast<const __nv_bfloat16*>(mixed_qkv.data_ptr());
  const auto* a_ptr = static_cast<const __nv_bfloat16*>(a.data_ptr());
  const auto* b_ptr = static_cast<const __nv_bfloat16*>(b.data_ptr());
  const auto* gate_ptr = static_cast<const __nv_bfloat16*>(output_gate.data_ptr());
  auto* out_ptr = static_cast<__nv_bfloat16*>(out.data_ptr());
  const auto run = [&]<bool Sig, int Split, bool Skip>() {
    return launch<Sig, Split, Skip>(grid, stream, token_smem_bytes, qkv, a_ptr, b_ptr,
                                    static_cast<const float*>(a_log.data_ptr()), dt_bias.data_ptr(),
                                    static_cast<const int*>(state_indices.data_ptr()),
                                    static_cast<const int*>(cu_seqlens.data_ptr()),
                                    static_cast<const int*>(num_accepted_tokens.data_ptr()),
                                    static_cast<float*>(state.data_ptr()), gate_ptr, norm_weight.data_ptr(), out_ptr,
                                    skip_ptr, H, HV, width, dt_bias_type, nw_bf16, static_cast<float>(scale),
                                    static_cast<float>(norm_eps), strides);
  };
  const auto by_split = [&]<bool Sig, bool Skip>() {
    return split == 4 ? run.template operator()<Sig, 4, Skip>()
         : split == 2 ? run.template operator()<Sig, 2, Skip>()
                      : run.template operator()<Sig, 1, Skip>();
  };
  cudaError_t error;
  if (sigmoid) {
    error = has_skip ? by_split.template operator()<true, true>() : by_split.template operator()<true, false>();
  } else {
    error = has_skip ? by_split.template operator()<false, true>() : by_split.template operator()<false, false>();
  }
  TORCH_CHECK(error == cudaSuccess, "meow_gdn_split launch failed: ", cudaGetErrorString(error));
}

}  // namespace meow_gdn

TORCH_LIBRARY(meow_gdn, m) {
  m.def(
      "mtp_split(Tensor mixed_qkv, Tensor a, Tensor b, Tensor a_log, Tensor dt_bias, Tensor state_indices, "
      "Tensor cu_seqlens, Tensor num_accepted_tokens, Tensor(s!) state, Tensor output_gate, Tensor norm_weight, "
      "Tensor(o!) out, float scale, float norm_eps, str output_gate_activation, Tensor? skip, int split_v) -> ()");
}

TORCH_LIBRARY_IMPL(meow_gdn, CUDA, m) { m.impl("mtp_split", &meow_gdn::mtp_split); }
