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
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <cfloat>
#include <cmath>
#include <cstring>

#include "common/mx_quant.cuh"
#include "common/pdl.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/group_wise_quant_config.cuh"

namespace halops {

// Two FP4 E2M1 codes (x in the low nibble), rounded to nearest with ties away
// from zero and -0 coded as +0. cvt rounds ties to even, so the inputs are
// first moved off the midpoints: kExactInputs (bf16 / fp16 times a power of
// two, at most 11 significant bits) cannot lie within an ulp below a midpoint,
// so the caller scales them by 1 + FLT_EPSILON; otherwise the midpoints that
// would round down to an even code (0.25, 1.25, 2.5, 5) are moved one ulp up.
template <class C, bool kExactInputs>
__device__ __forceinline__ uint8_t quantize_to_fp4x2(float2 v) {
    const auto away = [](float x) {
        const uint32_t b = __float_as_uint(x);
        const uint32_t a = b & C::kAbsMask;
        const bool tie = ((a - C::kTieBase) & ~C::kTieIgnoreBits) == 0 ||
                         a == C::kTieQuarter;
        return __uint_as_float(b + tie);
    };
    v = __fadd2_rn(v, make_float2(0.0f, 0.0f));
    if constexpr (!kExactInputs) {
        v = make_float2(away(v.x), away(v.y));
    }
    return __nv_cvt_float2_to_fp4x2(v, __NV_E2M1, cudaRoundNearest);
}

// UE4M3 scale: for non-negative values the __nv_fp8_e4m3 bit pattern equals
// UE4M3 (sign bit 0, bias 7).
__device__ __forceinline__ uint8_t float32_to_ue4m3(float val) {
    val = fmaxf(fminf(val, mxfp8::kE4m3Max), 0.0f);
    __nv_fp8_e4m3 fp8_val(val);
    uint8_t bits;
    memcpy(&bits, &fp8_val, sizeof(uint8_t));
    return bits;
}

__device__ __forceinline__ float ue4m3_to_float32(uint8_t bits) {
    __nv_fp8_e4m3 fp8_val;
    memcpy(&fp8_val, &bits, sizeof(uint8_t));
    return static_cast<float>(fp8_val);
}

// One thread per quantization group. With USE_SWIZZLE, kb_dim % 4 == 0, so the
// 4 groups of one SfAtom word sit in 4 adjacent lanes of one row and store
// their scales as one 32-bit word.
template <typename T, QuantMode MODE, bool USE_SWIZZLE, bool USE_PDL>
__global__ void group_wise_quant_kernel(const T* __restrict__ input, int64_t ld,
                                        void* __restrict__ output_quant,
                                        void* __restrict__ output_sf, int m,
                                        int k, int kb_dim) {
    using C = GroupWiseQuantCfg<MODE>;
    constexpr int GROUP_SIZE = C::kGroupSize;
    using Traits = TypeTraits<T>;
    constexpr int NUM_LOAD_VEC = GROUP_SIZE / Traits::elem_per_float4;

    const int total_groups = (USE_SWIZZLE ? AlignSfM(m) : m) * kb_dim;
    uint8_t* const sf = reinterpret_cast<uint8_t*>(output_sf);

    if constexpr (USE_PDL) {
        pdl_wait();
        pdl_trigger();
    }

    for (int group_idx = blockIdx.x * blockDim.x + threadIdx.x;
         group_idx < total_groups; group_idx += gridDim.x * blockDim.x) {
        const int row = group_idx / kb_dim;
        const int kb = group_idx % kb_dim;
        const int k_start = kb * GROUP_SIZE;
        const int64_t sf_off = USE_SWIZZLE
                                   ? mxfp8::sf_atom_offset(row, kb, kb_dim)
                                   : int64_t(row) * kb_dim + kb;
        const bool sf_lead = !USE_SWIZZLE || kb % mxfp8::kAtomCols == 0;
        if (row >= m) {
            if (sf_lead) {
                if constexpr (USE_SWIZZLE) {
                    *reinterpret_cast<uint32_t*>(sf + sf_off) = 0;
                } else {
                    sf[sf_off] = 0;
                }
            }
            continue;
        }

        const float4* input_vec =
            reinterpret_cast<const float4*>(input + row * ld + k_start);
        float vals[GROUP_SIZE];
#pragma unroll
        for (int i = 0; i < NUM_LOAD_VEC; ++i) {
            const float4 v = input_vec[i];
            const T* elem_ptr = reinterpret_cast<const T*>(&v);
#pragma unroll
            for (int j = 0; j < Traits::elem_per_float4; ++j) {
                vals[i * Traits::elem_per_float4 + j] =
                    Traits::to_float(elem_ptr[j]);
            }
        }

        uint8_t scale_byte;
        if constexpr (IsFp4(MODE)) {
            float amax = mxfp8::kAmaxFloor;
#pragma unroll
            for (int i = 0; i < GROUP_SIZE; ++i) {
                amax = fmaxf(amax, fabsf(vals[i]));
            }
            float inv_scale;
            if constexpr (MODE == QuantMode::W4A4NVFP4) {
                scale_byte = float32_to_ue4m3(amax / C::kFp4Max);
                if (scale_byte == 0 && amax > 0.0f) {
                    scale_byte = 0x01;
                }
                inv_scale = 1.0f / ue4m3_to_float32(scale_byte);
            } else {
                scale_byte = mxfp8::ue8m0_scale(amax / C::kFp4Max, inv_scale);
                inv_scale *= 1.0f + FLT_EPSILON;
            }
            constexpr bool kExactInputs = MODE == QuantMode::W4A4MXFP4;
            uint8_t fp4[GROUP_SIZE / 2];
#pragma unroll
            for (int i = 0; i < GROUP_SIZE; i += 2) {
                fp4[i / 2] = quantize_to_fp4x2<C, kExactInputs>(make_float2(
                    fminf(fmaxf(vals[i] * inv_scale, -C::kFp4Max), C::kFp4Max),
                    fminf(fmaxf(vals[i + 1] * inv_scale, -C::kFp4Max),
                          C::kFp4Max)));
            }
            using Packed = cute::conditional_t<GROUP_SIZE == C::kMxGroupSize,
                                               uint4, uint2>;
            *reinterpret_cast<Packed*>(
                reinterpret_cast<uint8_t*>(output_quant) + row * (k / 2) +
                k_start / 2) = *reinterpret_cast<const Packed*>(fp4);
        } else {
            uint4 codes[2];
            scale_byte = mxfp8::quant_e4m3_group(vals, codes);
            uint4* out = reinterpret_cast<uint4*>(
                reinterpret_cast<uint8_t*>(output_quant) + row * k + k_start);
            out[0] = codes[0];
            out[1] = codes[1];
        }

        if constexpr (USE_SWIZZLE) {
            const uint32_t word = mxfp8::sf_quad_word(scale_byte);
            if (sf_lead) {
                *reinterpret_cast<uint32_t*>(sf + sf_off) = word;
            }
        } else {
            sf[sf_off] = scale_byte;
        }
    }
}

}  // namespace halops
