// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cutlass/cutlass.h>

#include <cstdint>

#include "common/mx_quant.cuh"
#include "common/pdl.cuh"

namespace halops {

template <class C>
CUTE_DEVICE void rms_load_group(const __nv_bfloat16* src,
                                float (&v)[mxfp8::kGroup]) {
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < mxfp8::kGroup / C::kVec; ++i) {
        const uint4 u = reinterpret_cast<const uint4*>(src)[i];
        const auto* e = reinterpret_cast<const __nv_bfloat16*>(&u);
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < C::kVec; ++j)
            v[i * C::kVec + j] = __bfloat162float(e[j]);
    }
}

template <class C, bool kSwizzle>
__global__ void __launch_bounds__(C::kMaxThreads)
    rms_norm_quant_kernel(const __nv_bfloat16* __restrict__ x, int64_t ld,
                          const __nv_bfloat16* __restrict__ gamma, float eps,
                          int m, int k, uint8_t* __restrict__ q,
                          uint8_t* __restrict__ sf) {
    constexpr int kG = mxfp8::kGroup;
    __shared__ float warp_sums[C::kMaxThreads / cutlass::NumThreadsPerWarp];

    const int row = blockIdx.x;
    const int g = threadIdx.x;
    const int kb_dim = k / kG;
    const bool active = g < kb_dim;
    const int64_t sf_off = kSwizzle ? mxfp8::sf_atom_offset(row, g, kb_dim)
                                    : int64_t(row) * kb_dim + g;
    const bool sf_lead = g % mxfp8::kAtomCols == 0;

    float w[kG];
    if (active) rms_load_group<C>(gamma + g * kG, w);

    pdl_wait();
    pdl_trigger();

    if (kSwizzle && row >= m) {
        if (active && sf_lead) *reinterpret_cast<uint32_t*>(sf + sf_off) = 0;
        return;
    }

    float v[kG];
    float sum_sq = 0.0f;
    if (active) {
        rms_load_group<C>(x + row * ld + g * kG, v);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kG; ++i) sum_sq += v[i] * v[i];
    }
    CUTLASS_PRAGMA_UNROLL
    for (int s = cutlass::NumThreadsPerWarp / 2; s > 0; s /= 2) {
        sum_sq += __shfl_xor_sync(~0u, sum_sq, s);
    }
    const int warp = g / cutlass::NumThreadsPerWarp;
    const int lane = g % cutlass::NumThreadsPerWarp;
    const int warps = blockDim.x / cutlass::NumThreadsPerWarp;
    if (warps > 1) {
        if (lane == 0) warp_sums[warp] = sum_sq;
        __syncthreads();
        sum_sq = 0.0f;
        for (int i = 0; i < warps; ++i) sum_sq += warp_sums[i];
    }
    if (!active) return;

    const float rrms = rsqrtf(sum_sq / k + eps);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kG; ++i) {
        v[i] = __bfloat162float(__float2bfloat16_rn(v[i] * rrms * w[i]));
    }
    uint4 codes[2];
    const uint8_t e = mxfp8::quant_e4m3_group(v, codes);
    uint4* out = reinterpret_cast<uint4*>(q + int64_t(row) * k + g * kG);
    out[0] = codes[0];
    out[1] = codes[1];
    if constexpr (kSwizzle) {
        const uint32_t word = mxfp8::sf_quad_word(e);
        if (sf_lead) *reinterpret_cast<uint32_t*>(sf + sf_off) = word;
    } else {
        sf[sf_off] = e;
    }
}

}  // namespace halops
