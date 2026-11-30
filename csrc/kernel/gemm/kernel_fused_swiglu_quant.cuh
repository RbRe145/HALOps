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

#include "common/mx_quant.cuh"
#include "kernel/gemm/fused_swiglu_quant_config.cuh"
#include "kernel/gemm/fused_swiglu_quant_utils.cuh"

namespace halops {

/// Maps |val| to the E2M1 magnitude code and merges the sign bit.
template <class C>
__device__ __forceinline__ uint8_t quantize_to_fp4_code(float val) {
    uint8_t sign = (val < 0.0f) ? C::kFp4Sign : 0x0;
    float abs_val = fabsf(val);
    uint8_t mag;
    if (abs_val < C::kFp4Bound0)
        mag = 0;
    else if (abs_val < C::kFp4Bound1)
        mag = 1;
    else if (abs_val < C::kFp4Bound2)
        mag = 2;
    else if (abs_val < C::kFp4Bound3)
        mag = C::kFp4Mag3;
    else if (abs_val < C::kFp4Bound4)
        mag = C::kFp4Mag4;
    else if (abs_val < C::kFp4Bound5)
        mag = C::kFp4Mag5;
    else if (abs_val < C::kFp4Bound6)
        mag = C::kFp4Mag6;
    else
        mag = C::kFp4Mag7;
    return sign | mag;
}

/// Fused SwiGLU + quantization with scales written directly in CUTLASS SfAtom
/// layout (out_scale [E*M, kb_dim] uint8).
///   C::kGroupElems == 16: FP4 E2M1, two values per byte, UE4M3 scale per 16.
///   C::kGroupElems == 32: FP8 E4M3, UE8M0 scale per 32.
/// input is [E*M, 2H] with gate = [:, :H], up = [:, H:]. Rows past
/// token_nums_per_expert[e] within each expert are skipped.
template <class C>
__global__ void FusedSwigluQuantKernel(
    const typename C::InT* __restrict__ input,
    const int* __restrict__ token_nums_per_expert, void* __restrict__ out_quant,
    uint8_t* __restrict__ out_scale, int64_t group_num, int64_t group_size,
    int64_t hidden_size, int64_t kb_dim) {
    using T = typename C::InT;
    using Fp8 = typename C::Fp8;

    int tid = threadIdx.x;
    int lane = tid & (kWarp - 1);
    int warp = tid >> C::kWarpShift;
    int num_warps = blockDim.x >> C::kWarpShift;

    extern __shared__ int smem[];
    int* smem_cumsum = smem;

    if (tid == 0) {
        smem_cumsum[0] = 0;
        for (int i = 0; i < group_num; ++i) {
            smem_cumsum[i + 1] = smem_cumsum[i] + token_nums_per_expert[i];
        }
    }
    __syncthreads();

    int total_tokens = smem_cumsum[group_num];

    using VecBF16 = AlignedVector<T, C::kVecBf16>;
    using VecFP8_16 = AlignedVector<Fp8, C::kVecFp8>;
    using VecFP8_8 = AlignedVector<Fp8, C::kVecBf16>;

    int cached_expert = -1;
    int cached_cumsum_lo = 0;
    int cached_cumsum_hi = 0;

    for (int64_t block_id = static_cast<int64_t>(blockIdx.x);
         block_id < total_tokens; block_id += gridDim.x) {
        int64_t expert, token_in_expert;
        if (lane == 0) {
            int bid = static_cast<int>(block_id);
            if (bid >= cached_cumsum_lo && bid < cached_cumsum_hi) {
                expert = cached_expert;
                token_in_expert = bid - cached_cumsum_lo;
            } else {
                int lo = 0, hi = static_cast<int>(group_num) + 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (smem_cumsum[mid] <= bid)
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                expert = static_cast<int64_t>(lo - 1);
                token_in_expert =
                    bid - static_cast<int64_t>(smem_cumsum[lo - 1]);
                cached_expert = static_cast<int>(expert);
                cached_cumsum_lo = smem_cumsum[lo - 1];
                cached_cumsum_hi = smem_cumsum[lo];
            }
        }
        expert = __shfl_sync(C::kFullMask, expert, 0);
        token_in_expert = __shfl_sync(C::kFullMask, token_in_expert, 0);
        cached_expert = __shfl_sync(C::kFullMask, cached_expert, 0);
        cached_cumsum_lo = __shfl_sync(C::kFullMask, cached_cumsum_lo, 0);
        cached_cumsum_hi = __shfl_sync(C::kFullMask, cached_cumsum_hi, 0);

        int64_t token = expert * group_size + token_in_expert;
        const T* in = input + token * hidden_size * 2;

        if constexpr (C::kGroupElems == C::kFp4GroupElems) {
            int64_t num_groups = hidden_size / C::kGroupElems;
            int num_k_tiles = kb_dim / C::kGroupsPerTile;

            int n_tile = static_cast<int>(token_in_expert) / C::kAtomRows;
            int pos = static_cast<int>(token_in_expert) % C::kAtomRows;
            int mn_i = pos % C::kAtomLaneRows;
            int mn_j = pos / C::kAtomLaneRows;
            int64_t sfatom_mn_base =
                expert * group_size * kb_dim +
                static_cast<int64_t>(n_tile) * num_k_tiles * C::kAtomBytes +
                mn_i * C::kFp4MnStride + mn_j * C::kGroupsPerTile;

            uint8_t* out_ptr = reinterpret_cast<uint8_t*>(out_quant) +
                               token * (hidden_size / 2);

            for (int64_t g = tid; g < num_groups; g += blockDim.x) {
                int64_t base = g * C::kGroupElems;

                VecBF16 x1_vec, x2_vec;
                Load(in + base, &x1_vec);
                Load(in + hidden_size + base, &x2_vec);

                float vals[C::kGroupElems];
                float amax = 0.f;
#pragma unroll
                for (int i = 0; i < C::kVecBf16; ++i) {
                    float x1 = static_cast<float>(x1_vec[i]);
                    float x2 = static_cast<float>(x2_vec[i]);
                    float y = x2 * x1 * __frcp_rn(1.f + expf(-x1));
                    vals[i] = y;
                    amax = fmaxf(amax, fabsf(y));
                }

                Load(in + base + C::kVecBf16, &x1_vec);
                Load(in + hidden_size + base + C::kVecBf16, &x2_vec);
#pragma unroll
                for (int i = 0; i < C::kVecBf16; ++i) {
                    float x1 = static_cast<float>(x1_vec[i]);
                    float x2 = static_cast<float>(x2_vec[i]);
                    float y = x2 * x1 * __frcp_rn(1.f + expf(-x1));
                    vals[C::kVecBf16 + i] = y;
                    amax = fmaxf(amax, fabsf(y));
                }

                amax = fmaxf(amax, C::kEpsilon);

                float scale = amax / C::kFp4Max;
                uint8_t scale_byte = mxfp8::float32_to_ue4m3(scale);
                if (scale_byte == 0 && amax > 0.f) scale_byte = 0x01;
                float scale_decoded = mxfp8::ue4m3_to_float32(scale_byte);
                float inv_scale = 1.f / scale_decoded;

                uint8_t fp4_codes[C::kGroupElems];
#pragma unroll
                for (int i = 0; i < C::kGroupElems; ++i) {
                    float scaled = vals[i] * inv_scale;
                    scaled = fminf(fmaxf(scaled, -C::kFp4Max), C::kFp4Max);
                    fp4_codes[i] = quantize_to_fp4_code<C>(scaled);
                }
#pragma unroll
                for (int i = 0; i < C::kGroupElems; i += 2) {
                    out_ptr[base / 2 + i / 2] =
                        (fp4_codes[i + 1] << C::kFp4Shift) | fp4_codes[i];
                }

                int k_tile = g / C::kGroupsPerTile;
                int sf_l = g % C::kGroupsPerTile;
                int64_t sf_offset =
                    sfatom_mn_base + k_tile * C::kAtomBytes + sf_l;
                out_scale[sf_offset] = scale_byte;
            }

        } else {
            auto* out = reinterpret_cast<Fp8*>(out_quant) + token * hidden_size;

            const float inv_fp8_max = 1.f / mxfp8::kE4m3Max;
            const int64_t num_iters = hidden_size / C::kTileElems;
            const int64_t hidden_size_scale = num_iters;
            const int64_t n_scale =
                ceil_div_i64(hidden_size_scale, C::kGroupsPerTile);
            const int64_t hs4_sfatom = n_scale * C::kGroupsPerTile;

            int n_tile = static_cast<int>(token_in_expert) / C::kAtomRows;
            int pos = static_cast<int>(token_in_expert) % C::kAtomRows;
            int lane_sfatom = C::kGroupsPerTile * (pos % C::kAtomLaneRows) +
                              pos / C::kAtomLaneRows;
            int64_t sfatom_token_base =
                expert * group_size * kb_dim +
                static_cast<int64_t>(n_tile) * hs4_sfatom * C::kAtomBytes +
                lane_sfatom * C::kGroupsPerTile;

            for (int64_t iter_quad = warp;
                 iter_quad < num_iters / C::kTilesPerQuad;
                 iter_quad += num_warps) {
                int64_t iter0 = iter_quad * C::kTilesPerQuad;
                int64_t base = iter0 * C::kTileElems + lane * C::kVecFp8;

                VecBF16 x1_lo, x1_hi, x2_lo, x2_hi;
                Load(in + base, &x1_lo);
                Load(in + base + C::kVecBf16, &x1_hi);
                Load(in + base + hidden_size, &x2_lo);
                Load(in + base + hidden_size + C::kVecBf16, &x2_hi);

                float v[C::kVecFp8];
                float my_amax = 0.f;

#pragma unroll
                for (int i = 0; i < C::kVecBf16; ++i) {
                    float x1 = static_cast<float>(x1_lo[i]);
                    float x2 = static_cast<float>(x2_lo[i]);
                    float y = x2 * x1 / (1.f + expf(-x1));
                    v[i] = y;
                    my_amax = fmaxf(my_amax, fabsf(y));
                }
#pragma unroll
                for (int i = 0; i < C::kVecBf16; ++i) {
                    float x1 = static_cast<float>(x1_hi[i]);
                    float x2 = static_cast<float>(x2_hi[i]);
                    float y = x2 * x1 * __frcp_rn(1.f + expf(-x1));
                    v[i + C::kVecBf16] = y;
                    my_amax = fmaxf(my_amax, fabsf(y));
                }

                float pair_amax =
                    fmaxf(my_amax, __shfl_xor_sync(C::kFullMask, my_amax, 1));
                pair_amax = fmaxf(pair_amax, C::kEpsilon);

                float raw_scale = fmaxf(pair_amax * inv_fp8_max, C::kEpsilon);
                uint32_t raw_bits = __float_as_int(raw_scale);
                int biased_exp = static_cast<int>(
                    (raw_bits >> C::kF32MantBits) & C::kExpMask);
                int has_frac = (raw_bits & C::kMantMask) ? 1 : 0;
                int ue8m0_exp = min(biased_exp + has_frac, C::kMaxBiasedExp);
                float inv_scale = __int_as_float((C::kMaxBiasedExp - ue8m0_exp)
                                                 << C::kF32MantBits);

                VecFP8_16 q_vec;
#pragma unroll
                for (int i = 0; i < C::kVecFp8; ++i) {
                    q_vec[i] = static_cast<Fp8>(v[i] * inv_scale);
                }

                Store(q_vec, out + base);

                int tile_lane0 = lane & ~(C::kLanesPerTile - 1);
                int g1 = __shfl_sync(C::kFullMask, ue8m0_exp,
                                     tile_lane0 | C::kQuadLane1);
                int g2 = __shfl_sync(C::kFullMask, ue8m0_exp,
                                     tile_lane0 | C::kQuadLane2);
                int g3 = __shfl_sync(C::kFullMask, ue8m0_exp,
                                     tile_lane0 | C::kQuadLane3);
                if ((lane & (C::kLanesPerTile - 1)) == 0) {
                    int group_idx = lane >> C::kLanesPerTileShift;
                    uint32_t packed =
                        static_cast<uint32_t>(ue8m0_exp) |
                        (static_cast<uint32_t>(g1) << C::kByte1Shift) |
                        (static_cast<uint32_t>(g2) << C::kByte2Shift) |
                        (static_cast<uint32_t>(g3) << C::kByte3Shift);
                    *reinterpret_cast<uint32_t*>(out_scale + sfatom_token_base +
                                                 (iter0 + group_idx) *
                                                     C::kAtomBytes) = packed;
                }
            }

            int64_t quad_done =
                (num_iters / C::kTilesPerQuad) * C::kTilesPerQuad;
            int64_t rem_pair_start = quad_done / 2;
            for (int64_t iter_pair = rem_pair_start + warp;
                 iter_pair < num_iters / 2; iter_pair += num_warps) {
                int64_t iter0 = iter_pair * 2;
                int64_t base = iter0 * C::kTileElems + lane * C::kVecBf16;

                VecBF16 x1_vec, x2_vec;
                Load(in + base, &x1_vec);
                Load(in + base + hidden_size, &x2_vec);

                float v2[C::kVecBf16];
                float amax0 = 0.f;
                float amax1 = 0.f;

#pragma unroll
                for (int i = 0; i < C::kVecBf16; ++i) {
                    float x1 = static_cast<float>(x1_vec[i]);
                    float x2 = static_cast<float>(x2_vec[i]);
                    float y = x2 * x1 * __frcp_rn(1.f + expf(-x1));
                    v2[i] = y;
                    if (i < C::kVecHalf)
                        amax0 = fmaxf(amax0, fabsf(y));
                    else
                        amax1 = fmaxf(amax1, fabsf(y));
                }

                float my_amax = fmaxf(amax0, amax1);
                float p1 =
                    fmaxf(my_amax, __shfl_xor_sync(C::kFullMask, my_amax, 1));
                float group32_amax =
                    fmaxf(p1, __shfl_xor_sync(C::kFullMask, p1, 2));
                group32_amax = fmaxf(group32_amax, C::kEpsilon);

                float raw_s = fmaxf(group32_amax * inv_fp8_max, C::kEpsilon);
                uint32_t bits_s = __float_as_int(raw_s);
                int bexp_s =
                    static_cast<int>((bits_s >> C::kF32MantBits) & C::kExpMask);
                int hfrac_s = (bits_s & C::kMantMask) ? 1 : 0;
                int ue_exp = min(bexp_s + hfrac_s, C::kMaxBiasedExp);
                float inv_s = __int_as_float((C::kMaxBiasedExp - ue_exp)
                                             << C::kF32MantBits);

                VecFP8_8 q_vec2;
#pragma unroll
                for (int i = 0; i < C::kVecBf16; ++i) {
                    q_vec2[i] = static_cast<Fp8>(v2[i] * inv_s);
                }
                Store(q_vec2, out + base);

                int half_base = (lane < C::kHalfWarp) ? 0 : C::kHalfWarp;
                int e1 = __shfl_sync(C::kFullMask, ue_exp,
                                     half_base + C::kPairLane1);
                int e2 = __shfl_sync(C::kFullMask, ue_exp,
                                     half_base + C::kPairLane2);
                int e3 = __shfl_sync(C::kFullMask, ue_exp,
                                     half_base + C::kPairLane3);
                if ((lane & (C::kHalfWarp - 1)) == 0) {
                    uint32_t packed =
                        static_cast<uint32_t>(ue_exp) |
                        (static_cast<uint32_t>(e1) << C::kByte1Shift) |
                        (static_cast<uint32_t>(e2) << C::kByte2Shift) |
                        (static_cast<uint32_t>(e3) << C::kByte3Shift);
                    int64_t my_iter =
                        (lane < C::kHalfWarp) ? iter0 : (iter0 + 1);
                    *reinterpret_cast<uint32_t*>(out_scale + sfatom_token_base +
                                                 my_iter * C::kAtomBytes) =
                        packed;
                }
            }

            if (num_iters & 1) {
                int64_t iter = num_iters - 1;
                if (warp == (num_iters / 2) % num_warps ||
                    num_iters / 2 < static_cast<int64_t>(num_warps)) {
                    using VecBF16_4 = AlignedVector<T, C::kVecHalf>;
                    using VecFP8_4 = AlignedVector<Fp8, C::kVecHalf>;
                    VecBF16_4 rx1, rx2;
                    VecFP8_4 rq;

                    int64_t rbase = iter * C::kTileElems + lane * C::kVecHalf;
                    if (rbase < hidden_size) {
                        Load(in + rbase, &rx1);
                        Load(in + rbase + hidden_size, &rx2);

                        float rv[C::kVecHalf];
                        float ramax = 0.f;
#pragma unroll
                        for (int i = 0; i < C::kVecHalf; ++i) {
                            float x1 = static_cast<float>(rx1[i]);
                            float x2 = static_cast<float>(rx2[i]);
                            float y = x2 * x1 * __frcp_rn(1.f + expf(-x1));
                            rv[i] = y;
                            ramax = fmaxf(ramax, fabsf(y));
                        }

#pragma unroll
                        for (int offset = C::kTailReduceStart; offset > 0;
                             offset >>= 1)
                            ramax = fmaxf(
                                ramax,
                                __shfl_xor_sync(C::kFullMask, ramax, offset));
                        ramax = fmaxf(ramax, C::kEpsilon);

                        float raw_r = fmaxf(ramax * inv_fp8_max, C::kEpsilon);
                        uint32_t bits_r = __float_as_int(raw_r);
                        int bexp_r = static_cast<int>(
                            (bits_r >> C::kF32MantBits) & C::kExpMask);
                        int hfrac_r = (bits_r & C::kMantMask) ? 1 : 0;
                        int ue_exp_r = min(bexp_r + hfrac_r, C::kMaxBiasedExp);
                        float inv_sr = __int_as_float(
                            (C::kMaxBiasedExp - ue_exp_r) << C::kF32MantBits);
#pragma unroll
                        for (int i = 0; i < C::kVecHalf; ++i) {
                            rq[i] = static_cast<Fp8>(rv[i] * inv_sr);
                        }

                        int s1 =
                            __shfl_sync(C::kFullMask, ue_exp_r, C::kTailLane1);
                        int s2 =
                            __shfl_sync(C::kFullMask, ue_exp_r, C::kTailLane2);
                        int s3 =
                            __shfl_sync(C::kFullMask, ue_exp_r, C::kTailLane3);
                        if (lane == 0) {
                            uint32_t packed =
                                static_cast<uint32_t>(ue_exp_r) |
                                (static_cast<uint32_t>(s1) << C::kByte1Shift) |
                                (static_cast<uint32_t>(s2) << C::kByte2Shift) |
                                (static_cast<uint32_t>(s3) << C::kByte3Shift);
                            *reinterpret_cast<uint32_t*>(
                                out_scale + sfatom_token_base +
                                iter * C::kAtomBytes) = packed;
                        }

                        Store(rq, out + rbase);
                    }
                }
            }
        }
    }
}

}  // namespace halops
