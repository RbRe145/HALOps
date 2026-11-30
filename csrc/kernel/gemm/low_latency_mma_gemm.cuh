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

#include <iterator>
#include <utility>

#include "common/pdl.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_low_latency_mma_gemm.cuh"
#include "kernel/gemm/low_latency_utils.cuh"

namespace halops {

inline void EncodeLlTmaDescs(LlGemmParams& params, int block_n) {
    const uint64_t m = params.m;
    const uint64_t n = params.n;
    const uint64_t k = params.k;
    const uint64_t k1 = params.k1;
    const uint64_t n_split = params.n_split;
    const uint32_t elem_strides[3] = {1, 1, 1};

    const auto encode_a = [&](CUtensorMap* desc, const void* ptr,
                              uint64_t cols) {
        const uint64_t dims[2] = {cols, m};
        const uint32_t box[2] = {LlGemmConfig::KGroupK,
                                 LlGemmConfig::KAtomRows};
        TORCH_CHECK(
            cuTensorMapEncodeTiled(
                desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr),
                dims, &cols, box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
            "low_latency_mma_gemm: input TMA descriptor encoding failed");
    };
    const auto encode_b = [&](CUtensorMap* desc, const void* ptr, uint64_t rows,
                              uint64_t cols) {
        const uint64_t dims[3] = {LlGemmConfig::KGroupK, rows,
                                  cols / LlGemmConfig::KGroupK};
        const uint64_t strides[2] = {cols, LlGemmConfig::KGroupK};
        const uint32_t box[3] = {LlGemmConfig::KGroupK,
                                 static_cast<uint32_t>(block_n),
                                 LlGemmConfig::KBPhaseGroups};
        TORCH_CHECK(
            cuTensorMapEncodeTiled(
                desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr),
                dims, strides, box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
            "low_latency_mma_gemm: weight TMA descriptor encoding failed");
    };
    const auto encode_sfb = [&](CUtensorMap* desc, const void* ptr,
                                uint64_t rows, uint64_t stride, uint64_t cols) {
        const uint64_t dims[2] = {cols / LlGemmConfig::KGroupK, rows};
        const uint32_t box[2] = {static_cast<uint32_t>(ll_scale_pitch(cols)),
                                 static_cast<uint32_t>(block_n)};
        TORCH_CHECK(
            cuTensorMapEncodeTiled(
                desc, CU_TENSOR_MAP_DATA_TYPE_INT32, 2, const_cast<void*>(ptr),
                dims, &stride, box, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS,
            "low_latency_mma_gemm: sfb TMA descriptor encoding failed");
    };

    encode_a(&params.a_desc, params.ptr_a, k1);
    encode_b(&params.b_desc, params.ptr_b, n_split, k1);
    encode_sfb(&params.sfb_desc, params.ptr_sfb, n_split, params.sfb_stride_mn,
               k1);
    if (params.ptr_a2) encode_a(&params.a_desc2, params.ptr_a2, k - k1);
    if (params.ptr_b2) {
        const uint64_t rows2 = params.ptr_a2 ? n : n - n_split;
        const uint64_t cols2 = params.ptr_a2 ? k - k1 : k;
        encode_b(&params.b_desc2, params.ptr_b2, rows2, cols2);
        encode_sfb(&params.sfb_desc2, params.ptr_sfb2, rows2,
                   params.sfb2_stride_mn, cols2);
    }
}

// Launches the kernel instance of KTiles x KRowsTiers x KStageTiers that
// matches tile and rows_a.
inline void LaunchLlKernel(LlGemmParams params, const LlTileSpec& tile,
                           int rows_a, int num_sms, bool use_pdl,
                           bool use_sigmoid, cudaStream_t stream) {
    EncodeLlTmaDescs(params, tile.block_n);
    const int n_tiles = params.n / tile.block_n;
    const int waves = (n_tiles + num_sms - 1) / num_sms;
    const int grid = (n_tiles + waves - 1) / waves;
    const int smem_bytes = ll_smem_plan<LlGemmConfig>(
                               tile.block_n / LlGemmConfig::KMmaN, tile.warps_k,
                               rows_a, params.k, params.k1, tile.stages)
                               .total_bytes;

    void (*kernel)(LlGemmParams) = nullptr;
    int threads = 0;
    constexpr int num_rows_tiers = std::size(LlGemmConfig::KRowsTiers);
    constexpr int num_stage_tiers = std::size(LlGemmConfig::KStageTiers);
    const auto pick_if_selected = [&](auto combo_index) {
        constexpr int combo = decltype(combo_index)::value;
        constexpr LlTileSpec spec =
            LlGemmConfig::KTiles[combo / (num_rows_tiers * num_stage_tiers)];
        constexpr int rows =
            LlGemmConfig::KRowsTiers[combo / num_stage_tiers % num_rows_tiers];
        constexpr int stages =
            LlGemmConfig::KStageTiers[combo % num_stage_tiers];
        if (spec.block_n != tile.block_n || spec.warps_k != tile.warps_k ||
            rows != rows_a || stages != tile.stages)
            return false;
        using Tile = LlTile<spec.block_n, spec.warps_k, rows, stages>;
        kernel =
            use_sigmoid
                ? (use_pdl
                       ? &low_latency_mma_gemm_kernel<Tile, true, false, true>
                       : &low_latency_mma_gemm_kernel<Tile, false, false, true>)
            : params.ptr_a2
                ? (use_pdl ? &low_latency_mma_gemm_kernel<Tile, true, true>
                           : &low_latency_mma_gemm_kernel<Tile, false, true>)
                : (use_pdl ? &low_latency_mma_gemm_kernel<Tile, true, false>
                           : &low_latency_mma_gemm_kernel<Tile, false, false>);
        threads = Tile::KThreads;
        return true;
    };
    [&]<int... Combos>(std::integer_sequence<int, Combos...>) {
        (pick_if_selected(std::integral_constant<int, Combos>{}) || ...);
    }(std::make_integer_sequence<int, std::size(LlGemmConfig::KTiles) *
                                          num_rows_tiers * num_stage_tiers>{});

    HALOPS_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(kernel, dim3(grid), dim3(threads),
                                          kNoCluster, smem_bytes, stream,
                                          use_pdl, params));
}

}  // namespace halops
