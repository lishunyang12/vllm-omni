// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#include <cuda_runtime.h>
#include <cstdint>

namespace magi2_rows {
constexpr int Width = 24576;
constexpr int Columns = 24;
constexpr int Rows = 56;
constexpr int TileK = 32;
constexpr int Stages = 4;
constexpr int XStride = TileK / 8 + 1;
constexpr int WStride = TileK / 2 + 1;
constexpr int XPitch = Rows * XStride;
constexpr int StagePitch = XPitch + (Columns / 2) * WStride;
using Pair = unsigned long long;

__device__ __forceinline__ void stage(std::uint32_t base, int slot, int k,
                                      int rows, const int4* x, const int4* w) {
    const std::uint32_t dst = base + slot * StagePitch * 16;
    const int tid = threadIdx.x;
    #pragma unroll
    for (int t = 0; t < Rows * TileK / 8; t += 32) {
        const int i = (t + tid) / (TileK / 8);
        const int j = tid % (TileK / 8);
        const int row = static_cast<int>(blockIdx.x) * Rows + i;
        const int index = (row < rows ? row : 0) * (Width / 8) + k * (TileK / 8) + j;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst + (i * XStride + j) * 16), "l"(x + index) : "memory");
    }
    #pragma unroll
    for (int t = 0; t < Columns * TileK / 4; t += 32) {
        const int i = (t + tid) / (TileK / 2);
        const int j = tid % (TileK / 2);
        const int index = i * (Width / 2) + k * (TileK / 2) + j;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;"
                     :: "r"(dst + (XPitch + i * WStride + j) * 16), "l"(w + index) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void accumulate(const int4* tile, Pair (&acc)[7][3]) {
    const auto* x = reinterpret_cast<const unsigned*>(tile + (threadIdx.x % 8) * XStride);
    const auto* w = reinterpret_cast<const Pair*>(tile + XPitch + (threadIdx.x / 8) * WStride);
    #pragma unroll
    for (int k = 0; k < TileK; ++k) {
        Pair weights[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            weights[j] = w[j * 8 * WStride + k];
        }
        #pragma unroll
        for (int i = 0; i < 7; ++i) {
            const unsigned pair = x[i * 8 * XStride * 4 + k / 2];
            const unsigned bits = (k & 1) ? (pair & 0xffff0000U) : (pair << 16);
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                asm("{ .reg .b64 v; mov.b64 v, {%1,%1}; fma.rn.f32x2 %0, v, %2, %0; }"
                    : "+l"(acc[i][j]) : "r"(bits), "l"(weights[j]));
            }
        }
    }
}

__global__ __launch_bounds__(32)
void project(const int4* __restrict__ x, const int4* __restrict__ w, Pair* __restrict__ y, int rows) {
    __shared__ int4 buffer[Stages * StagePitch];
    const auto base = static_cast<std::uint32_t>(__cvta_generic_to_shared(buffer));
    Pair acc[7][3] = {};
    #pragma unroll
    for (int k = 0; k < Stages - 1; ++k) {
        stage(base, k, k, rows, x, w);
    }
    int read = 0;
    int write = Stages - 1;
    #pragma unroll 1
    for (int k = 0; k < Width / TileK; ++k) {
        if (k + Stages - 1 < Width / TileK) {
            stage(base, write, k + Stages - 1, rows, x, w);
        } else {
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
        asm volatile("cp.async.wait_group %0;" :: "n"(Stages - 1) : "memory");
        __syncwarp();
        accumulate(buffer + read * StagePitch, acc);
        __syncwarp();
        write = read;
        read = read + 1 == Stages ? 0 : read + 1;
    }
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        const int row = blockIdx.x * Rows + i * 8 + threadIdx.x % 8;
        if (row < rows) {
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                y[row * (Columns / 2) + j * 4 + threadIdx.x / 8] = acc[i][j];
            }
        }
    }
}
}

extern "C" int magi2_mhc_project(const void* x, const void* w, void* out, int rows, void* stream) {
    using namespace magi2_rows;
    if (!x || !w || !out || rows <= 0 || rows > 65536 ||
        ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(w)) & 15) ||
        (reinterpret_cast<std::uintptr_t>(out) & 7)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    project<<<(rows + Rows - 1) / Rows, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const int4*>(x), static_cast<const int4*>(w), static_cast<Pair*>(out), rows);
    return static_cast<int>(cudaGetLastError());
}
