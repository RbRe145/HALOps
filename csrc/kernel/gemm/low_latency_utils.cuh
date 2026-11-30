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

#include <optional>

#include "common/ptx.cuh"
#include "kernel/gemm/low_latency_config.cuh"

namespace halops {

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float (&c)[LlGemmConfig::KAccFrag],
    const uint32_t (&a)[LlGemmConfig::KFragAWords],
    const uint32_t (&b)[LlGemmConfig::KFragBWords]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]),
          "+f"(c[LlGemmConfig::KAccFrag - 1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]),
          "r"(a[LlGemmConfig::KFragAWords - 1]), "r"(b[0]), "r"(b[1]));
}

// Byte `group` of a packed scale word is the UE8M0 exponent of that k-group.
__device__ __forceinline__ float decode_packed_ue8m0_word(uint32_t packed,
                                                          int group) {
    return __int_as_float(((packed >> (group * LlGemmConfig::KByteBits)) &
                           LlGemmConfig::KByteMask)
                          << LlGemmConfig::KFloatMantissaBits);
}

// One lane's mma fragment words of k-group `group` in a SWIZZLE_128B atom.
__device__ __forceinline__ uint2 ll_lds_atom(const uint8_t* atom, int row,
                                             int col, int group) {
    constexpr int kChunkMask = LlGemmConfig::KRowChunks - 1;
    const uint8_t* const row_ptr =
        atom + row * LlGemmConfig::KRowBytes + col * LlGemmConfig::KWordBytes;
    const int chunk0 = ((2 * group) ^ row) & kChunkMask;
    const int chunk1 = ((2 * group + 1) ^ row) & kChunkMask;
    return make_uint2(*reinterpret_cast<const uint32_t*>(
                          row_ptr + chunk0 * LlGemmConfig::KChunkBytes),
                      *reinterpret_cast<const uint32_t*>(
                          row_ptr + chunk1 * LlGemmConfig::KChunkBytes));
}

// Scale row pitch in int32 words; an odd number of 16-byte chunks avoids
// bank conflicts.
__host__ __device__ __forceinline__ int ll_scale_pitch(int k) {
    constexpr int kChunkWords = LlGemmConfig::KScaleChunkWords;
    const int words =
        (k / LlGemmConfig::KGroupK + kChunkWords - 1) & ~(kChunkWords - 1);
    return (words & kChunkWords) ? words : words + kChunkWords;
}

template <class C>
__host__ __device__ __forceinline__ int ll_scale_row_bytes(int k) {
    return (k / C::KScaleGroupK + C::KAlignBytes - 1) & ~(C::KAlignBytes - 1);
}

__device__ __forceinline__ float ll_sigmoid(float acc) {
    const float x = __bfloat162float(__float2bfloat16_rn(acc));
    return mul_rn_f32(
        __fdividef(1.0f, (1.0f + __expf(-x)) * LlGemmConfig::KSigmoidRescale),
        LlGemmConfig::KSigmoidRescale);
}

// With concat-K (k1 < k), each sfb slot holds the sfb rows and then the sfb2
// rows.
template <class C>
__host__ __device__ __forceinline__ LlSmemPlan
ll_smem_plan(int warps_n, int warps_k, int rows_a, int k, int k1, int stages) {
    constexpr int kBarBytes = sizeof(Barrier);
    const int outs = 2 * (rows_a / C::KAtomRows);
    const int acc_cols = C::KAccStages * warps_n;
    const int stage_bytes =
        warps_k * C::KBPhaseGroups * warps_n * C::KAtomBytes;
    const int bar_per_stage = kBarBytes * (warps_k + 1);
    const int a_bytes =
        (rows_a * k + C::KASlabAlignBytes - 1) & ~(C::KASlabAlignBytes - 1);
    constexpr int kSlotAlign = C::KSfbAlignBytes / sizeof(int32_t);
    const int sfa_pitch = ll_scale_pitch(k);
    const int sfb_pitch = ll_scale_pitch(k1);
    const int sfb2_pitch = k1 < k ? ll_scale_pitch(k - k1) : 0;
    const int sfb_slot_ints =
        (warps_n * C::KMmaN * (sfb_pitch + sfb2_pitch) + kSlotAlign - 1) &
        ~(kSlotAlign - 1);
    const int sfa_bytes = C::KWordBytes * C::KMaxM * sfa_pitch;
    const int sfb_bytes = C::KWordBytes * C::KSfbStages * sfb_slot_ints;
    const int bar_fixed =
        kBarBytes * (k / C::KGroupK + 1 + 2 * C::KSfbStages + 2 * acc_cols);
    const int acc_splits = warps_k * ll_warp_pair(warps_n);
    const int acc_bytes = acc_cols * acc_splits * kWarp * outs * sizeof(float);

    LlSmemPlan plan;
    plan.sfa_pitch = sfa_pitch;
    plan.sfb_pitch = sfb_pitch;
    plan.sfb2_pitch = sfb2_pitch;
    plan.sfb_slot_ints = sfb_slot_ints;
    plan.fixed_bytes = a_bytes + sfa_bytes + (C::KSfbAlignBytes - 1) +
                       sfb_bytes + bar_fixed + acc_bytes + (C::KAlignBytes - 1);
    plan.per_stage_bytes = stage_bytes + bar_per_stage;
    plan.b_off = a_bytes;
    plan.sfa_off = plan.b_off + stage_bytes * stages;
    plan.sfb_off = (plan.sfa_off + sfa_bytes + C::KSfbAlignBytes - 1) &
                   ~(C::KSfbAlignBytes - 1);
    plan.bars_off = plan.sfb_off + sfb_bytes;
    plan.acc_off = (plan.bars_off + bar_fixed + bar_per_stage * stages +
                    C::KAlignBytes - 1) &
                   ~(C::KAlignBytes - 1);
    plan.total_bytes = plan.acc_off + acc_bytes;
    return plan;
}

inline int LlFitStages(int warps_n, int warps_k, int rows_a, int k, int k1) {
    const LlSmemPlan plan =
        ll_smem_plan<LlGemmConfig>(warps_n, warps_k, rows_a, k, k1, 0);
    const int budget = LlGemmConfig::KSmemBudgetBytes - plan.fixed_bytes;
    int fit = 0;
    for (const int stages : LlGemmConfig::KStageTiers) {
        if (stages * plan.per_stage_bytes <= budget) fit = stages;
    }
    return fit;
}

template <class C>
inline void ResolveLlShapes(const torch::Tensor& input,
                            const torch::Tensor& weight,
                            const torch::Tensor& sfa, const torch::Tensor& sfb,
                            const std::optional<torch::Tensor>& input2,
                            const std::optional<torch::Tensor>& weight2,
                            const std::optional<torch::Tensor>& sfa2,
                            const std::optional<torch::Tensor>& sfb2,
                            const std::optional<torch::Tensor>& output2) {
    const int m = input.size(0);
    const int n = weight.size(0);
    const int n2 = output2.has_value() ? weight2->size(0) : 0;
    const int k = weight.size(1) + (input2.has_value() ? weight2->size(1) : 0);
    TORCH_CHECK(
        input2.has_value() == sfa2.has_value() &&
            weight2.has_value() == sfb2.has_value() &&
            weight2.has_value() == (input2.has_value() != output2.has_value()),
        "weight2 / sfb2 must come with either input2 / sfa2 or "
        "output2");
    TORCH_CHECK(m <= C::KMaxM, "low_latency_mma_gemm supports M <= ", C::KMaxM,
                ", got M=", m);
    TORCH_CHECK(n % C::KMmaN == 0 && n2 % C::KMmaN == 0,
                "low_latency_mma_gemm weight rows must be divisible by ",
                C::KMmaN, ", got ", n, " and ", n2);
    TORCH_CHECK(k % (C::KGroupK * C::KBPhaseGroups) == 0,
                "low_latency_mma_gemm K must be divisible by ",
                C::KGroupK * C::KBPhaseGroups, ", got K=", k);
    TORCH_CHECK(!input2.has_value() ||
                    input.size(1) % (C::KScaleGroupK * C::KAlignBytes) == 0,
                "concat-K K1 must be a multiple of ",
                C::KScaleGroupK * C::KAlignBytes, ", got K1=", input.size(1));

    const auto scale_ok = [](const torch::Tensor& scale, int rows) {
        return scale.size(0) == rows && scale.stride(0) % C::KAlignBytes == 0;
    };
    TORCH_CHECK(
        scale_ok(sfa, m) && scale_ok(sfb, n) &&
            (!sfa2.has_value() || scale_ok(*sfa2, m)) &&
            (!sfb2.has_value() || scale_ok(*sfb2, weight2->size(0))),
        "sfa / sfb / sfa2 / sfb2 must be plain row-major [rows, K / 32] "
        "scales (group_wise_quant(..., use_swizzle=False)) with a row stride "
        "that is a multiple of 16 bytes; got sfa ",
        sfa.sizes(), " strides ", sfa.strides(), ", sfb ", sfb.sizes(),
        " strides ", sfb.strides());
}

// stages == 0 when no tile fits.
inline LlTileSpec SelectLlTile(int n, int k, int k1, int rows_a, int n_split,
                               int sm_count) {
    LlTileSpec best;
    double best_cost = 0.0;
    int best_warps = 0;
    for (const LlTileSpec& tile : LlGemmConfig::KTiles) {
        if (n % tile.block_n != 0 || n_split % tile.block_n != 0 ||
            (k / LlGemmConfig::KGroupK) %
                    (LlGemmConfig::KBPhaseGroups * tile.warps_k) !=
                0)
            continue;
        const int warps_n = tile.block_n / LlGemmConfig::KMmaN;
        const int stages = LlFitStages(warps_n, tile.warps_k, rows_a, k, k1);
        if (stages == 0) continue;
        const int warps = warps_n * tile.warps_k;
        const int waves = (n / tile.block_n + sm_count - 1) / sm_count;
        const double cost =
            waves * tile.block_n * (1.0 + LlGemmConfig::KCostIssue / warps) *
            (warps_n == 1 ? LlGemmConfig::KCostNarrowTile : 1.0) *
            (stages == 1 ? LlGemmConfig::KCostSingleStage : 1.0);
        const bool better =
            best.stages == 0 || cost < best_cost ||
            (cost == best_cost &&
             (warps > best_warps ||
              (warps == best_warps && tile.block_n > best.block_n)));
        if (better) {
            best = {tile.block_n, tile.warps_k, stages};
            best_cost = cost;
            best_warps = warps;
        }
    }
    return best;
}

}  // namespace halops
