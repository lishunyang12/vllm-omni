// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cuda/ptx>

namespace {
namespace ptx = cuda::ptx;
using BF16 = __nv_bfloat16;
constexpr int kTile = 128 * 64;

struct alignas(128) Scratch {
  BF16 data[14 * kTile];
  uint64_t input_ready[8], input_free[4], hidden_ready[4], hidden_free[4],
      hidden_visible[2];
  uint64_t gate_ready[3], gate_free[3], down_ready[5], down_free[5],
      down_start[5], gate_start[5];
  uint64_t acc_ready[2], acc_free[2];
  uint32_t tmem;

  __device__ __forceinline__ BF16* input(int k) {
    return data + (k < 4 ? k : k + 6) * kTile;
  }
  __device__ __forceinline__ BF16* weight(int slot) {
    return data + (4 + 2 * slot) * kTile;
  }
};
static_assert(sizeof(Scratch) <= 227 * 1024);
__device__ __forceinline__ bool elect_lane() {
  uint32_t v;
  asm volatile(
      "{ .reg .pred p; elect.sync _|p, 0xffffffff; selp.u32 %0,1,0,p; }"
      : "=r"(v));
  return v;
}

__device__ __forceinline__ void wait(uint64_t* bar, uint32_t phase) {
  while (!ptx::mbarrier_try_wait_parity(bar, phase, 10000000u)) {
  }
}

__device__ __forceinline__ int source(int route, int count) {
  return route < count ? route >> 3 : 0;
}

__device__ __forceinline__ uint32_t descriptor(const BF16* ptr) {
  return 0x10000u | (uint32_t(__cvta_generic_to_shared(ptr)) >> 4);
}

__device__ __forceinline__ void issue_mma(uint32_t acc, uint32_t ax,
                                          uint32_t bx, bool keep) {
  constexpr uint32_t op = (8u << 24) | (32u << 17) | 0x490u;
  constexpr uint64_t high = (2ull << 61) | (1ull << 46) | (64ull << 32);
  asm volatile("mov.b32 %0,%1;" : "=r"(ax) : "r"(ax));
  asm volatile("mov.b32 %0,%1;" : "=r"(bx) : "r"(bx));
#pragma unroll
  for (int z = 0; z < 4; ++z) {
    ptx::tcgen05_mma(ptx::kind_f16, ptx::cta_group_1, acc, high | (ax + 2 * z),
                     high | (bx + 2 * z), op, keep || z != 0);
  }
}

__device__ __forceinline__ void gather_activations(Scratch& s, int blocks,
                                                   const CUtensorMap* x,
                                                   const CUtensorMap* h,
                                                   const int4* ids, int count,
                                                   int warp) {
  int lane = threadIdx.x & 31;
  if (lane >= 8) return;
  const int group = warp * 8 + lane;
#pragma unroll 1
  for (int m = blockIdx.x, t = 0; m < blocks; m += gridDim.x, ++t) {
    int4 r = ids[m * 32 + group];
    int a = source(r.x, count), b = source(r.y, count), c = source(r.z, count),
        d = source(r.w, count);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (t)
        wait(k < 4 ? s.input_free + k : s.gate_start + 3 + (k - 4) / 2,
             (t - 1) & 1);
      auto* ready = s.input_ready + k;
      ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
                                     ptx::space_shared, ready, 512u);
      const int coord[5] = {k * 64, a, b, c, d};
      ptx::cp_async_bulk_tensor_tile_gather4(
          ptx::space_shared, ptx::space_global, s.input(k) + group * 256, x,
          coord, ready);
    }
    if (lane == 0) {
      const int block = blockIdx.x;
#pragma unroll 1
      for (int i = warp; i < 32; i += 4) {
        if (i < 4 || (i >= 16 && i < 20))
          wait(s.hidden_visible + (i >> 4), t & 1);
        wait(s.hidden_free + warp, (i >> 2) & 1);
        auto* ready = s.hidden_ready + warp;
        ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
                                       ptx::space_shared, ready, 2u * kTile);

        const int coord[2] = {0, (block * 32 + i) * 128};
        ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global,
                                  s.input(warp), h, coord, ready);
      }
    }
  }
}

__device__ __forceinline__ void stream_weights(Scratch& s, int blocks,
                                               const CUtensorMap* gate,
                                               const CUtensorMap* down,
                                               const int* expert, int worker) {
  if (!elect_lane()) return;
#pragma unroll 1
  for (int m = blockIdx.x, t = 0; m < blocks; m += gridDim.x, ++t) {
    const int e = expert[m];
#pragma unroll 1
    for (int q = worker; q < 128; q += 3) {
      const int n = q >> 3;
      if (q < 3) {
        if (t) wait(s.gate_start + worker, (t - 1) & 1);
      } else
        wait(s.gate_free + worker, ((q / 3) - 1 + t * (worker == 2)) & 1);
      auto* ready = s.gate_ready + worker;
      ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
                                     ptx::space_shared, ready, 4u * kTile);
      const int coord[3] = {(q & 7) * 64, n * 128, e * 2};
      ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global,
                                s.weight(worker), gate, coord, ready);
    }
#pragma unroll 1
    for (int q = worker; q < 64; q += 3) {
      int slot = q % 5;
      if (q < 5)
        wait(s.down_start + slot, t & 1);
      else
        wait(s.down_free + slot, ((q / 5) - 1 + t * (slot == 4)) & 1);
      auto* ready = s.down_ready + slot;
      ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
                                     ptx::space_shared, ready, 4u * kTile);
      int k = q >> 1, side = q & 1;
      const int coord[2] = {k * 64, e * 512 + side * 256};
      ptx::cp_async_bulk_tensor(ptx::space_shared, ptx::space_global,
                                s.weight(slot), down, coord, ready);
    }
  }
}

__device__ __forceinline__ void multiply(Scratch& s, int blocks) {
  const uint32_t a = descriptor(s.input(0)), b = descriptor(s.weight(0));
  if (!elect_lane()) return;
#pragma unroll 1
  for (int m = blockIdx.x, t = 0; m < blocks; m += gridDim.x, ++t) {
    int slot = 0, phase = t & 1;
#pragma unroll 1
    for (int j = 0; j < 16; ++j) {
      const int d = j & 1;
      if (t || j >= 2) wait(s.acc_free + d, ((j >> 1) + t + 1) & 1);
      const uint32_t acc = s.tmem + d * 256;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (!j) wait(s.input_ready + k, t & 1);
        wait(s.gate_ready + slot, phase ^ (slot == 2 && (t & 1)));
        ptx::tcgen05_fence_after_thread_sync();
        issue_mma(acc, a + (k < 4 ? k : k + 6) * (kTile / 8),
                  b + slot * (kTile / 4), k != 0);
        if (j == 15 && k >= 5)
          ptx::tcgen05_commit(ptx::cta_group_1, s.down_start + slot);
        else
          ptx::tcgen05_commit(ptx::cta_group_1, s.gate_free + slot);
        if (j == 15) {
          if (k < 4) ptx::tcgen05_commit(ptx::cta_group_1, s.hidden_free + k);
          if (k == 5 || k == 7)
            ptx::tcgen05_commit(ptx::cta_group_1,
                                s.down_start + 3 + (k - 5) / 2);
        }
        if (++slot == 3) {
          slot = 0;
          phase ^= 1;
        }
      }
      ptx::tcgen05_commit(ptx::cta_group_1, s.acc_ready + d);
    }
#pragma unroll 2
    for (int q = 0; q < 64; ++q) {
      const int k = q >> 1, d = q & 1;
      const int slot = q % 5;
      if (!k) wait(s.acc_free + d, (t + 1) & 1);
      if (!d) wait(s.hidden_ready + (k & 3), (k >> 2) & 1);
      wait(s.down_ready + slot, (q / 5 + t * (slot != 4)) & 1);
      ptx::tcgen05_fence_after_thread_sync();
      issue_mma(s.tmem + d * 256, a + (k & 3) * (kTile / 8),
                b + slot * (kTile / 4), k != 0);
      if (q >= 59)
        ptx::tcgen05_commit(ptx::cta_group_1, s.gate_start + slot);
      else
        ptx::tcgen05_commit(ptx::cta_group_1, s.down_free + slot);
      if (d) {
        if (k >= 28)
          ptx::tcgen05_commit(ptx::cta_group_1, s.input_free + (k & 3));
        else
          ptx::tcgen05_commit(ptx::cta_group_1, s.hidden_free + (k & 3));
      }
      if (k == 31) ptx::tcgen05_commit(ptx::cta_group_1, s.acc_ready + d);
    }
  }
}

__device__ __forceinline__ float2 broadcast(float a) {
  return make_float2(a, a);
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float reciprocal_normal(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float2 denominator_pair(float2 x) {
  const float factor = __uint_as_float(0x3bbb989du);
  float2 bound{__saturatef(__fmaf_rn(x.x, factor, .5f)),
               __saturatef(__fmaf_rn(x.y, factor, .5f))};
  const float2 bias =
      __ffma2_rd(bound, broadcast(252.f), broadcast(12582913.f));
  const float2 integral = __fadd2_rn(bias, broadcast(-12583039.f));
  const float2 frac = __ffma2_rn(x, broadcast(__uint_as_float(0x3fb8aa3bu)),
                                 make_float2(-integral.x, -integral.y));
  const float2 r = __ffma2_rn(x, broadcast(__uint_as_float(0x32a57060u)), frac);
  const float2 factor_pow{__uint_as_float(__float_as_uint(bias.x) << 23),
                          __uint_as_float(__float_as_uint(bias.y) << 23)};
  return __ffma2_rn(make_float2(ex2(r.x), ex2(r.y)), factor_pow,
                    broadcast(1.f));
}

__device__ __forceinline__ float2 reciprocal_scaled(float2 d) {
  const float2 scaled = __fmul2_rn(d, broadcast(.25f));
  float2 r{reciprocal_normal(scaled.x), reciprocal_normal(scaled.y)};
  return __fmul2_rn(r, broadcast(.25f));
}

__device__ __forceinline__ float2 sigmoid(float2 x) {
  return reciprocal_scaled(denominator_pair(x));
}

__device__ __forceinline__ float scalar_sigmoid(float x) {
  const float denominator = 1.f + expf(x);
  float result;
  asm("div.full.f32 %0, 0f3f800000, %1;" : "=f"(result) : "f"(denominator));
  return result;
}

__global__ void check_activation(int* mismatch) {
  bool failed = false;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < 0x80000000u;
       i += gridDim.x * blockDim.x) {
    const float2 gate = {fminf(__uint_as_float(i), 7.f),
                         fminf(__uint_as_float(~i), 7.f)};
    const float2 x = __fmul2_rn(gate, make_float2(-1.702f, -1.702f));
    const float2 value = sigmoid(x);
    failed |= __float_as_uint(value.x) != __float_as_uint(scalar_sigmoid(x.x));
    failed |= __float_as_uint(value.y) != __float_as_uint(scalar_sigmoid(x.y));
  }
  if (failed) atomicExch(mismatch, 1);
}

__device__ __forceinline__ uint32_t activate(uint32_t g0, uint32_t g1,
                                             uint32_t u0, uint32_t u1) {
  float2 gate = {fminf(__uint_as_float(g0), 7.f),
                 fminf(__uint_as_float(g1), 7.f)};
  float2 up = {fmaxf(fminf(__uint_as_float(u0), 7.f), -7.f),
               fmaxf(fminf(__uint_as_float(u1), 7.f), -7.f)};
  float2 x = __fmul2_rn(gate, make_float2(-1.702f, -1.702f));
  float2 sig = sigmoid(x);
  float2 y =
      __fmul2_rn(__fmul2_rn(gate, sig), __fadd2_rn(up, make_float2(1.f, 1.f)));
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(y.y), "f"(y.x));
  return out;
}

__device__ __forceinline__ void release(uint64_t* bar) {
  ptx::tcgen05_fence_before_thread_sync();
  __syncwarp();
  if (elect_lane()) ptx::mbarrier_arrive(bar);
}

__device__ __forceinline__ void write8(void* ptr, const uint32_t* v) {
  asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"l"(ptr),
               "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]),
               "r"(v[6]), "r"(v[7])
               : "memory");
}

__device__ __forceinline__ void epilogue(Scratch& s, int blocks, BF16* hidden,
                                         float* out) {
  const int row = threadIdx.x & 127, side = threadIdx.x >> 7;
  const uint32_t base = s.tmem + ((row & 96) << 16);
#pragma unroll 1
  for (int m = blockIdx.x, t = 0; m < blocks; m += gridDim.x, ++t) {
    const size_t h = blockIdx.x;
#pragma unroll 1
    for (int j = 0; j < 16; ++j) {
      const int d = j & 1;
      wait(s.acc_ready + d, ((j >> 1) + t) & 1);
      ptx::tcgen05_fence_after_thread_sync();
      uint32_t gate[32], up[32];
      ptx::tcgen05_ld_32x32b(gate, base + side * 32 + d * 256);
      ptx::tcgen05_ld_32x32b(up, base + side * 32 + d * 256 + 128);
      ptx::tcgen05_wait_ld();
      release(s.acc_free + d);
      BF16* dst = hidden + ((h * 32 + j * 2 + side / 2) * 128 + row) * 64 +
                  (side & 1) * 32;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        uint32_t v[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          int i = q * 16 + 2 * r;
          v[r] = activate(gate[i], gate[i + 1], up[i], up[i + 1]);
        }
        write8(dst + q * 16, v);
      }
      if ((j & 7) == 7) {
        ptx::fence_proxy_async(ptx::space_global);
        __syncwarp();
        if (elect_lane()) ptx::mbarrier_arrive(s.hidden_visible + (j >> 3));
      }
    }
#pragma unroll 1
    for (int d = 0; d < 2; ++d) {
      wait(s.acc_ready + d, t & 1);
      ptx::tcgen05_fence_after_thread_sync();
      float* dst = out + (size_t(m) * 128 + row) * 512 + d * 256 + side * 64;
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        uint32_t v[32];
        ptx::tcgen05_ld_32x32b(v, base + side * 64 + d * 256 + z * 32);
        ptx::tcgen05_wait_ld();
        if (z) release(s.acc_free + d);
#pragma unroll
        for (int q = 0; q < 4; ++q) write8(dst + z * 32 + q * 8, v + q * 8);
      }
    }
  }
}

__device__ __forceinline__ int row_tiles(const int* padded) {
  int rows;
  asm volatile("ld.global.u32 %0,[%1];" : "=r"(rows) : "l"(padded) : "memory");
  return rows / 128;
}

__global__ __launch_bounds__(768, 1) void magi2_bank(
    const __grid_constant__ CUtensorMap x,
    const __grid_constant__ CUtensorMap g,
    const __grid_constant__ CUtensorMap d,
    const __grid_constant__ CUtensorMap h, BF16* hidden,
    float* __restrict__ out, const int4* __restrict__ ids,
    const int* __restrict__ expert, const int* __restrict__ padded, int count) {
  extern __shared__ __align__(1024) char arena[];
  auto& s = *reinterpret_cast<Scratch*>(arena);
  const int warp = threadIdx.x >> 5;
  if (warp == 0) {
    ptx::tcgen05_alloc(ptx::cta_group_1, &s.tmem, 512u);
    ptx::tcgen05_relinquish_alloc_permit(ptx::cta_group_1);
    if (elect_lane()) {
#pragma unroll
      for (int i = 0; i < 8; ++i) ptx::mbarrier_init(s.input_ready + i, 32u);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ptx::mbarrier_init(s.input_free + i, 1u);
        ptx::mbarrier_init(s.hidden_ready + i, 1u);
        ptx::mbarrier_init(s.hidden_free + i, 1u);
      }
#pragma unroll
      for (int i = 0; i < 5; ++i) {
        ptx::mbarrier_init(s.gate_start + i, 1u);
        ptx::mbarrier_init(s.down_start + i, 1u);
        ptx::mbarrier_init(s.down_ready + i, 1u);
        ptx::mbarrier_init(s.down_free + i, 1u);
        if (i < 3) {
          ptx::mbarrier_init(s.gate_ready + i, 1u);
          ptx::mbarrier_init(s.gate_free + i, 1u);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        ptx::mbarrier_init(s.hidden_visible + i, 16u);
        ptx::mbarrier_init(s.acc_ready + i, 1u);
        ptx::mbarrier_init(s.acc_free + i, 16u);
      }
      ptx::fence_mbarrier_init(ptx::sem_release, ptx::scope_cluster);
    }
  }
  ptx::tcgen05_fence_before_thread_sync();
  __syncthreads();
  ptx::tcgen05_fence_after_thread_sync();
  if (warp < 16) {
    ptx::setmaxnreg_inc(ptx::n32_t<96>{});
    epilogue(s, row_tiles(padded), hidden, out);
  } else if (warp < 20) {
    ptx::setmaxnreg_dec(ptx::n32_t<40>{});
    gather_activations(s, row_tiles(padded), &x, &h, ids, count, warp - 16);
  } else {
    ptx::setmaxnreg_dec(ptx::n32_t<56>{});
    const int blocks = row_tiles(padded);
    if (warp < 23) stream_weights(s, blocks, &g, &d, expert, warp - 20);
    if (warp == 23) multiply(s, blocks);
  }
  ptx::tcgen05_fence_before_thread_sync();
  __syncthreads();
  ptx::tcgen05_fence_after_thread_sync();
  if (warp == 0) ptx::tcgen05_dealloc(ptx::cta_group_1, s.tmem, 512u);
}

CUresult encode(CUtensorMap& map, void* ptr, int width, int rows, int height,
                int planes = 0) {
  cuuint64_t shape[3] = {unsigned(width), unsigned(rows), unsigned(planes)};
  cuuint64_t bytes[2] = {2 * shape[0], 2 * shape[0] * shape[1]};
  cuuint32_t box[3] = {64, unsigned(height), 2}, stride[3] = {1, 1, 1};
  return cuTensorMapEncodeTiled(
      &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, planes ? 3 : 2, ptr, shape, bytes, box,
      stride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
}  // namespace

extern "C" int magi_check_activation(int* mismatch, cudaStream_t stream) {
  check_activation<<<8192, 256, 0, stream>>>(mismatch);
  return int(cudaGetLastError());
}

extern "C" int magi_bank(int sms, int count, int capacity, int num_experts, void* x,
                         void* gate, void* down, void* hidden, void* out,
                         const int4* ids, const int* expert, const int* padded,
                         cudaStream_t stream) {
  if ((num_experts != 512 && num_experts != 1024) || sms < 1 || sms > INT32_MAX / (128 * 32) ||
      count < 16 || count % 16 || capacity < count || capacity % 128 ||
      reinterpret_cast<uintptr_t>(out) % 32 ||
      reinterpret_cast<uintptr_t>(hidden) % 32 ||
      reinterpret_cast<uintptr_t>(ids) % 16)
    return -1;
  CUtensorMap a, b, c, h;
  if (auto rc = encode(a, x, 512, count / 8, 1)) return -1000 - int(rc);
  if (auto rc = encode(b, gate, 512, 2048, 128, 2 * num_experts))
    return -2000 - int(rc);
  if (auto rc = encode(c, down, 2048, num_experts * 512, 256))
    return -3000 - int(rc);
  if (auto rc = encode(h, hidden, 64, sms * 128 * 32, 128)) return -4000 - int(rc);
  auto rc = cudaFuncSetAttribute(
      magi2_bank, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Scratch));
  if (rc != cudaSuccess) return int(rc);
  magi2_bank<<<sms, 768, sizeof(Scratch), stream>>>(
      a, b, c, h, static_cast<BF16*>(hidden), static_cast<float*>(out), ids,
      expert, padded, count);
  return int(cudaGetLastError());
}
