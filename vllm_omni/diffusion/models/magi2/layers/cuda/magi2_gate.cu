// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include <cuda.h>
#include <cuda/ptx>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
namespace ptx = cuda::ptx;

using BF16 = __nv_bfloat16;
using Barrier = uint64_t;
constexpr int kThreads = 768;
constexpr int kStages = 3;
constexpr int kRows = 128;
constexpr int kK = 64;
constexpr int kInputElements = kRows * kK;
constexpr int kWeightElements = 2 * kRows * kK;

struct alignas(128) Storage {
  BF16 input[8][kInputElements];
  BF16 weight[kStages][kWeightElements];
  Barrier input_ready[8], input_free[8];
  Barrier weight_ready[kStages], weight_free[kStages];
  Barrier accumulator_ready[2], accumulator_free[2];
  uint32_t tmem;
};
static_assert(sizeof(Storage) <= 227 * 1024);

struct Layout {
  int blocks;
  static constexpr int kColumnShift = 5;

  __device__ int column(int m, int j) const {
    return (j + (m >> kColumnShift)) & 15;
  }
};

struct WeightRing {
  int slot = 0;
  int phase = 0;

  __device__ void advance() {
    if (++slot == kStages) {
      slot = 0;
      phase ^= 1;
    }
  }
};

__device__ __forceinline__ bool elect_lane() {
  uint32_t chosen;
  asm volatile(
      "{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0, 1, 0, p; }"
      : "=r"(chosen));
  return chosen;
}

__device__ __forceinline__ void wait(Barrier* bar, uint32_t phase) {
  while (!ptx::mbarrier_try_wait_parity(bar, phase, 10000000u)) {
  }
}

__device__ __forceinline__ uint64_t descriptor(const BF16* ptr) {
  return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) |
         (uint64_t(__cvta_generic_to_shared(ptr)) >> 4);
}

__device__ __forceinline__ int source(int route, int count) {
  return route < count ? route >> 3 : 0;
}

__device__ __forceinline__ void gather(Storage& s, Layout layout,
                                       const CUtensorMap* map, const int4* ids,
                                       int count, int warp) {
  const int group = warp * 8 + (threadIdx.x & 31);
  if ((threadIdx.x & 31) >= 8) return;
#pragma unroll 1
  for (int m = blockIdx.x, it = 0; m < layout.blocks; m += gridDim.x, ++it) {
    const int4 r = ids[m * 32 + group];
    const int r0 = source(r.x, count), r1 = source(r.y, count);
    const int r2 = source(r.z, count), r3 = source(r.w, count);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (it) wait(&s.input_free[k], (it - 1) & 1);
      auto* ready = &s.input_ready[k];
      ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
                                     ptx::space_shared, ready, 4 * kK * 2u);
      const int coord[5] = {k * kK, r0, r1, r2, r3};
      ptx::cp_async_bulk_tensor_tile_gather4(
          ptx::space_shared, ptx::space_global, &s.input[k][group * 4 * kK],
          map, coord, ready);
    }
  }
}

__device__ __forceinline__ void stream_weights(Storage& s, Layout layout,
                                               const CUtensorMap* map,
                                               const int* experts, int slot) {
  if (!elect_lane()) return;
  int first = slot;
  int phase = 0;
  bool cold = true;
#pragma unroll 1
  for (int m = blockIdx.x; m < layout.blocks; m += gridDim.x) {
    const int expert = experts[m];
#pragma unroll 1
    for (int q = first; q < 128; q += kStages) {
      const int k = (q & 7) * kK;
      const int n = layout.column(m, q >> 3) * kRows;
      if (!cold) wait(&s.weight_free[slot], phase ^ 1);
      auto* ready = &s.weight_ready[slot];
      ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
                                     ptx::space_shared, ready,
                                     2u * kWeightElements);
      const int coord[3] = {k, n, 2 * expert};
      ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global,
                                s.weight[slot], map, coord, ready);
      phase ^= 1;
      cold = false;
    }
    if (++first == kStages) first = 0;
  }
}

__device__ __forceinline__ void multiply(Storage& s, Layout layout) {
  constexpr uint32_t instruction = (8u << 24) | (32u << 17) | 0x490u;
  constexpr uint64_t high = (2ull << 61) | (1ull << 46) | (64ull << 32);
  const uint32_t a = uint32_t(descriptor(s.input[0]));
  const uint32_t b = uint32_t(descriptor(s.weight[0]));
  if (!elect_lane()) return;
  WeightRing ring;
#pragma unroll 1
  for (int m = blockIdx.x, it = 0; m < layout.blocks; m += gridDim.x, ++it) {
#pragma unroll 1
    for (int j = 0; j < 16; ++j) {
      const int slot = j & 1;
      if (it || j >= 2) wait(&s.accumulator_free[slot], ((j >> 1) + 1) & 1);
      const uint32_t acc = s.tmem + slot * 256;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int w = ring.slot;
        if (j == 0) wait(&s.input_ready[k], it & 1);
        wait(&s.weight_ready[w], ring.phase);
        ptx::tcgen05_fence_after_thread_sync();
        uint32_t ax = a + k * (kInputElements / 8);
        uint32_t bx = b + w * (kWeightElements / 8);
        asm volatile("mov.b32 %0, %1;" : "=r"(ax) : "r"(ax));
        asm volatile("mov.b32 %0, %1;" : "=r"(bx) : "r"(bx));
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          ptx::tcgen05_mma(ptx::kind_f16, ptx::cta_group_1, acc,
                           high | (ax + 2 * z), high | (bx + 2 * z),
                           instruction, k != 0 || z != 0);
        }
        ptx::tcgen05_commit(ptx::cta_group_1, &s.weight_free[w]);
        if (j == 15) ptx::tcgen05_commit(ptx::cta_group_1, &s.input_free[k]);
        ring.advance();
      }
      ptx::tcgen05_commit(ptx::cta_group_1, &s.accumulator_ready[slot]);
    }
  }
}

__device__ __forceinline__ float sigmoid(float x) {
  const float denominator = 1.0f + expf(x);
  float result;
  asm("div.full.f32 %0, 0f3f800000, %1;" : "=f"(result) : "f"(denominator));
  return result;
}

__device__ __forceinline__ uint32_t activate_pair(uint32_t g0, uint32_t g1,
                                                  uint32_t u0, uint32_t u1) {
  float2 gate{fminf(__uint_as_float(g0), 7.0f),
              fminf(__uint_as_float(g1), 7.0f)};
  float2 up{fmaxf(fminf(__uint_as_float(u0), 7.0f), -7.0f),
            fmaxf(fminf(__uint_as_float(u1), 7.0f), -7.0f)};
  float2 x = __fmul2_rn(gate, make_float2(-1.702f, -1.702f));
  float2 sig{sigmoid(x.x), sigmoid(x.y)};
  float2 y = __fmul2_rn(__fmul2_rn(gate, sig),
                         __fadd2_rn(up, make_float2(1.0f, 1.0f)));
  uint32_t pair;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pair) : "f"(y.y), "f"(y.x));
  return pair;
}

__device__ __forceinline__ void epilogue(Storage& s, Layout layout, BF16* out) {
  const int row = threadIdx.x & 127;
  const int side = threadIdx.x >> 7;
  const uint32_t base = s.tmem + ((row & 96) << 16) + side * 32;
#pragma unroll 1
  for (int m = blockIdx.x; m < layout.blocks; m += gridDim.x) {
#pragma unroll 1
    for (int j = 0; j < 16; ++j) {
      const int slot = j & 1;
      const int n = layout.column(m, j);
      BF16* dst = out + (size_t(m) * kRows + row) * 2048 + n * 128 + side * 32;
      wait(&s.accumulator_ready[slot], (j >> 1) & 1);
      ptx::tcgen05_fence_after_thread_sync();
      uint32_t gate[32], up[32];
      ptx::tcgen05_ld_32x32b(gate, base + 256 * slot);
      ptx::tcgen05_ld_32x32b(up, base + 256 * slot + 128);
      ptx::tcgen05_wait_ld();
      ptx::tcgen05_fence_before_thread_sync();
      __syncwarp();
      if (elect_lane()) ptx::mbarrier_arrive(&s.accumulator_free[slot]);

#pragma unroll
      for (int q = 0; q < 2; ++q) {
        uint32_t v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int y = q * 16 + 2 * k;
          v[k] = activate_pair(gate[y], gate[y + 1], up[y], up[y + 1]);
        }
        asm volatile(
            "st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
            :
            : "l"(dst + q * 16), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]),
              "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7])
            : "memory");
      }
    }
  }
}

__global__ __launch_bounds__(kThreads, 1) void gate_sm103(
    const __grid_constant__ CUtensorMap input_map,
    const __grid_constant__ CUtensorMap weight_map, BF16* __restrict__ out,
    const int4* __restrict__ ids, const int* __restrict__ experts,
    const int* __restrict__ padded, int count) {
  extern __shared__ __align__(1024) char arena[];
  auto& s = *reinterpret_cast<Storage*>(arena);
  const int warp = threadIdx.x >> 5;
  const Layout layout{*padded / kRows};
  if (warp == 0) {
    ptx::tcgen05_alloc(ptx::cta_group_1, &s.tmem, 512u);
    ptx::tcgen05_relinquish_alloc_permit(ptx::cta_group_1);
    if (elect_lane()) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        ptx::mbarrier_init(&s.input_ready[j], 32u);
        ptx::mbarrier_init(&s.input_free[j], 1u);
      }
#pragma unroll
      for (int j = 0; j < kStages; ++j) {
        ptx::mbarrier_init(&s.weight_ready[j], 1u);
        ptx::mbarrier_init(&s.weight_free[j], 1u);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        ptx::mbarrier_init(&s.accumulator_ready[j], 1u);
        ptx::mbarrier_init(&s.accumulator_free[j], 16u);
      }
      ptx::fence_mbarrier_init(ptx::sem_release, ptx::scope_cluster);
    }
  }
  ptx::tcgen05_fence_before_thread_sync();
  __syncthreads();
  ptx::tcgen05_fence_after_thread_sync();

  if (warp < 16) {
    ptx::setmaxnreg_inc(ptx::n32_t<96>{});
    epilogue(s, layout, out);
  } else {
    if (warp < 20)
      ptx::setmaxnreg_dec(ptx::n32_t<40>{});
    else
      ptx::setmaxnreg_dec(ptx::n32_t<56>{});
    if (warp < 20) gather(s, layout, &input_map, ids, count, warp - 16);
    if (warp == 20 || warp == 22 || warp == 23)
      stream_weights(s, layout, &weight_map, experts, warp == 20 ? 0 : warp - 21);
    if (warp == 21) multiply(s, layout);
  }
  ptx::tcgen05_fence_before_thread_sync();
  __syncthreads();
  ptx::tcgen05_fence_after_thread_sync();
  if (warp == 0) ptx::tcgen05_dealloc(ptx::cta_group_1, s.tmem, 512u);
}

CUresult encode(CUtensorMap* map, void* data, int rows, int planes) {
  const bool weights = planes != 0;
  cuuint64_t shape[3] = {512, unsigned(rows), unsigned(planes)};
  cuuint64_t bytes[2] = {1024, 1024 * shape[1]};
  cuuint32_t box[3] = {64, weights ? 128u : 1u, 2};
  cuuint32_t stride[3] = {1, 1, 1};
  return cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, weights ? 3 : 2, data, shape, bytes,
      box, stride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace

// Launch on the calling thread's current SM103 device and CUDA stream.
extern "C" int magi_gate(int sms, int count, int capacity, int num_experts,
                         void* x, void* w, void* out,
                         const int4* ids, const int* experts, const int* padded,
                         cudaStream_t stream) {
  if (sms <= 0 ||
      (num_experts != 512 && num_experts != 1024) || count < 16 || count % 16 ||
      capacity < count || capacity % 128 || reinterpret_cast<uintptr_t>(out) % 32 ||
      reinterpret_cast<uintptr_t>(ids) % 16) {
    return -1;
  }
  CUtensorMap input, weight;
  if (auto status = encode(&input, x, count / 8, 0)) return -1000 - int(status);
  if (auto status = encode(&weight, w, 2048, 2 * num_experts))
    return -2000 - int(status);
  auto status = cudaFuncSetAttribute(
      gate_sm103, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Storage));
  if (status != cudaSuccess) return int(status);
  gate_sm103<<<sms, kThreads, sizeof(Storage), stream>>>(
      input, weight, static_cast<BF16*>(out), ids, experts, padded, count);
  return int(cudaGetLastError());
}
