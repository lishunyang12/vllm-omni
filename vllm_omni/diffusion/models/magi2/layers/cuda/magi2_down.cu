// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cuda/ptx>

namespace {
namespace p = cuda::ptx;
using u32 = uint32_t;
using u64 = uint64_t;
using B = __nv_bfloat16;
#define D __device__ __forceinline__
constexpr int M = 128, K = 64;
template <int N, int S>
struct alignas(128) Workspace {
  B a[S][M * K];
  B b[S][N * K];
  u64 filled[S], used[S], ready[2], drained[2];
  u32 acc;
};
D bool issue() {
  u32 result;
  asm volatile("{ .reg .pred p; elect.sync _|p,0xffffffff; selp.u32 %0,1,0,p; }" : "=r"(result));
  return result;
}
D void wait(u64* pbar, u32 parity) {
  while (!p::mbarrier_try_wait_parity(pbar, parity, 10000000u)) {
  }
}
D u64 desc(const B* p) {
  return (2ull << 61) | (1ull << 46) | (64ull << 32) | (1ull << 16) |
         (u64(__cvta_generic_to_shared(p)) >> 4);
}
template <int N>
// Schedule groups of eight 128-row tiles per output stripe, with a short final group.
struct Plan {
  int ne, tail, bits;
  static constexpr int nb = 512 / N;
  static constexpr int lg = (N == 256 ? 1 : 2);
  D Plan(int rows, int shift) : ne(rows / M * nb), tail(ne & -(nb << shift)), bits(shift) {}
  D int row(int i) const {
    return i >= tail ? i >> lg : ((i >> lg) & -(1 << bits)) + (i & ((1 << bits) - 1));
  }
  D int col(int i) const { return i >= tail ? i & (nb - 1) : (i >> bits) & (nb - 1); }
};
template <int N, int S, int A>
// Independent A and B producers share the same four full and empty barriers.
D void load(Workspace<N, S>& x, Plan<N> l, const CUtensorMap* map, const int* experts) {
  if (!issue() || blockIdx.x >= l.ne) return;
  int next = A ? 0 : experts[l.row(blockIdx.x)];
#pragma unroll 1
  for (int i = blockIdx.x, t = 0; i < l.ne; i += gridDim.x, ++t) {
    const int tile = A ? l.row(i) * 128 : next * 512 + l.col(i) * N;
    if (!A && i + gridDim.x < l.ne) next = experts[l.row(i + gridDim.x)];
#pragma unroll 1
    for (int k = 0; k < 32; ++k) {
      int slot = k % S;
      int phase = (k / S) & 1;
      if (k >= S || t) wait(x.used + slot, phase ^ 1);
      int coord[2] = {k * K, tile};
      p::mbarrier_arrive_expect_tx(p::sem_release, p::scope_cta, p::space_shared, x.filled + slot,
                                   2u * (A ? M : N) * K);
      p::cp_async_bulk_tensor(p::space_shared, p::space_global, A ? x.a[slot] : x.b[slot], map,
                              coord, x.filled + slot);
    }
  }
}
template <int N, int S>
D void mma(Workspace<N, S>& x, Plan<N> l) {
  if (!issue()) return;
  constexpr u32 op = (8u << 24) | ((N / 8u) << 17) | 0x490u;
  u64 a = desc(x.a[0]), b = desc(x.b[0]);
#pragma unroll 1
  for (int i = blockIdx.x, t = 0; i < l.ne; i += gridDim.x, ++t) {
    int side = t & 1;
    if (t >= 2) wait(x.drained + side, ((t >> 1) - 1) & 1);
    u32 addr = x.acc + side * N;
#pragma unroll 1
    for (int k = 0; k < 32; k++) {
      int slot = k % S;
      wait(x.filled + slot, (k / S) & 1);
      p::tcgen05_fence_after_thread_sync();
#pragma unroll
      for (int j = 0; j < 4; j++) {
        p::tcgen05_mma(p::kind_f16, p::cta_group_1, addr, a + slot * M * K / 8 + 2 * j,
                       b + slot * N * K / 8 + 2 * j, op, k != 0 || j != 0);
      }
      p::tcgen05_commit(p::cta_group_1, x.used + slot);
    }
    p::tcgen05_commit(p::cta_group_1, x.ready + side);
  }
}
template <int N, int S, int V>
// Each warp group drains half the columns before releasing the accumulator.
D void store_raw(Workspace<N, S>& x, Plan<N> l, float* __restrict__ out) {
  const unsigned row = threadIdx.x & 127;
  const unsigned base = x.acc + ((row & 96) << 16) + (threadIdx.x >> 7) * (N / 2);
#pragma unroll 1
  for (int i = blockIdx.x, t = 0; i < l.ne; i += gridDim.x, t++) {
    float* dst =
        out + size_t(l.row(i) * 128 + row) * 512 + l.col(i) * N + (threadIdx.x >> 7) * (N / 2);
    wait(x.ready + (t & 1), (t >> 1) & 1);
    p::tcgen05_fence_after_thread_sync();
    u32 frag[N / 2];
#pragma unroll
    for (int part = 0; part < N / 2 / V; part++) {
      u32 vec[V];
      p::tcgen05_ld_32x32b(vec, base + (t & 1) * N + part * V);
      p::tcgen05_wait_ld();
#pragma unroll
      for (int r = 0; r < V; r++) frag[part * V + r] = vec[r];
    }
    p::tcgen05_fence_before_thread_sync();
    __syncwarp();
    if (issue()) p::mbarrier_arrive(x.drained + (t & 1));
#pragma unroll
    for (int q = 0; q < N / 2; q += 8) {
      asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(dst + q), "r"(frag[q]),
                   "r"(frag[q + 1]), "r"(frag[q + 2]), "r"(frag[q + 3]), "r"(frag[q + 4]),
                   "r"(frag[q + 5]), "r"(frag[q + 6]), "r"(frag[q + 7])
                   : "memory");
    }
  }
}
template <int N, int S, int V>
__global__ __launch_bounds__(384, 1) void m2_down(const __grid_constant__ CUtensorMap a,
                                                  const __grid_constant__ CUtensorMap b,
                                                  const int* __restrict__ exp,
                                                  const int* __restrict__ pad,
                                                  float* __restrict__ out) {
  extern __shared__ __align__(1024) char arena[];
  auto& x = *reinterpret_cast<Workspace<N, S>*>(arena);
  int warp = threadIdx.x / 32;
  Plan<N> plan(*pad, 3);
  if (warp == 0) {
    p::tcgen05_alloc(p::cta_group_1, &x.acc, 2u * N);
    p::tcgen05_relinquish_alloc_permit(p::cta_group_1);
    if (issue()) {
#pragma unroll
      for (int j = 0; j < S; ++j) {
        p::mbarrier_init(x.filled + j, 2u);
        p::mbarrier_init(x.used + j, 1u);
      }
      for (int j = 0; j < 2; ++j) {
        p::mbarrier_init(x.ready + j, 1u);
        p::mbarrier_init(x.drained + j, 8u);
      }
      p::fence_mbarrier_init(p::sem_release, p::scope_cluster);
    }
  }
  p::tcgen05_fence_before_thread_sync();
  __syncthreads();
  p::tcgen05_fence_after_thread_sync();
  if (warp < 8) {
    p::setmaxnreg_inc(p::n32_t<208>{});
    store_raw<N, S, V>(x, plan, out);
  } else {
    p::setmaxnreg_dec(p::n32_t<80>{});
    if (warp == 8) load<N, S, 1>(x, plan, &a, exp);
    if (warp == 9) load<N, S, 0>(x, plan, &b, exp);
    if (warp == 10) mma(x, plan);
  }
  p::tcgen05_fence_before_thread_sync();
  __syncthreads();
  p::tcgen05_fence_after_thread_sync();
  if (warp == 0) p::tcgen05_dealloc(p::cta_group_1, x.acc, 2u * N);
}

}  // namespace

// Write unweighted FP32 rows in physical route order. Padded rows are never read.
extern "C" int magi_down(int sms, int capacity, int num_experts, void* input, void* weights,
                         const int* experts, const int* padded, float* output,
                         cudaStream_t stream) {
  if ((num_experts != 512 && num_experts != 1024) || sms <= 0 || capacity < 128 ||
      capacity % 128 || reinterpret_cast<uintptr_t>(output) % 32)
    return -1;
  auto encode = [](CUtensorMap& map, void* data, int n, int height) {
    cuuint64_t shape[2] = {2048u, unsigned(n)}, bytes[1] = {4096u};
    cuuint32_t tile[2] = {64u, unsigned(height)}, stride[2] = {1, 1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, data, shape, bytes,
                                  tile, stride, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  };
  CUtensorMap a, b;
  if (auto rc = encode(a, input, capacity, 128)) return -1000 - int(rc);
  if (auto rc = encode(b, weights, num_experts * 512, 256)) return -2000 - int(rc);
  constexpr int size = sizeof(Workspace<256, 4>);
  static_assert(size <= 227 * 1024);
  auto rc =
      cudaFuncSetAttribute(m2_down<256, 4, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, size);
  if (rc != cudaSuccess) return int(rc);
  m2_down<256, 4, 16><<<sms, 384, size, stream>>>(a, b, experts, padded, output);
  return int(cudaGetLastError());
}
