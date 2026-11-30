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

#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_traits.cuh"

namespace halops {

template <typename KernelTraits>
void CheckGemmKernelLaunchParams(const GemmParams& params,
                                 int runtime_sm_count) {
    TORCH_CHECK(params.m > 0, "gemm_impl requires M > 0, got ", params.m);
    TORCH_CHECK(params.n > 0, "gemm_impl requires N > 0, got ", params.n);
    TORCH_CHECK(params.k > 0, "gemm_impl requires K > 0, got ", params.k);
    TORCH_CHECK(params.num_experts > 0,
                "gemm_impl requires num_experts > 0, got ", params.num_experts);
    TORCH_CHECK(
        runtime_sm_count > 0,
        "gemm_impl requires runtime_sm_count > 0 after cluster alignment, got ",
        runtime_sm_count);

    TORCH_CHECK(params.ptr_a != nullptr,
                "gemm_impl requires ptr_a to be non-null");
    TORCH_CHECK(params.ptr_b != nullptr,
                "gemm_impl requires ptr_b to be non-null");
    TORCH_CHECK(params.ptr_d != nullptr,
                "gemm_impl requires ptr_d to be non-null");
    TORCH_CHECK(params.ptr_sfa != nullptr,
                "gemm_impl requires ptr_sfa to be non-null");
    TORCH_CHECK(params.ptr_sfb != nullptr,
                "gemm_impl requires ptr_sfb to be non-null");
    if constexpr (KernelTraits::AddBias) {
        TORCH_CHECK(
            params.ptr_c != nullptr,
            "gemm_impl requires ptr_c to be non-null when AddBias is true");
    }
    if constexpr (KernelTraits::HasAlpha) {
        TORCH_CHECK(params.ptr_alpha != nullptr,
                    "gemm_impl requires ptr_alpha to be non-null when HasAlpha "
                    "is true");
        TORCH_CHECK(params.num_experts <= KernelTraits::KMaxAlphaExperts,
                    "gemm_impl requires num_experts <= ",
                    KernelTraits::KMaxAlphaExperts,
                    " when HasAlpha is true, got ", params.num_experts);
    }

    if constexpr (KernelTraits::KernelType == KernelMode::Dense) {
        TORCH_CHECK(params.num_experts == 1,
                    "Dense gemm_impl requires num_experts == 1, got ",
                    params.num_experts);
        TORCH_CHECK(params.max_m_per_expert == params.m,
                    "Dense gemm_impl requires max_m_per_expert == M, got "
                    "max_m_per_expert=",
                    params.max_m_per_expert, ", M=", params.m);
        TORCH_CHECK(params.masked_m == nullptr,
                    "Dense gemm_impl requires masked_m to be null");
        TORCH_CHECK(params.expert_ids == nullptr,
                    "Dense gemm_impl requires expert_ids to be null");
    } else if constexpr (KernelTraits::KernelType == KernelMode::Masked) {
        TORCH_CHECK(params.max_m_per_expert > 0,
                    "Masked gemm_impl requires max_m_per_expert > 0, got ",
                    params.max_m_per_expert);
        const int64_t expected_m =
            static_cast<int64_t>(params.num_experts) *
            static_cast<int64_t>(params.max_m_per_expert);
        TORCH_CHECK(static_cast<int64_t>(params.m) == expected_m,
                    "Masked gemm_impl requires M == num_experts * "
                    "max_m_per_expert, got M=",
                    params.m, ", num_experts=", params.num_experts,
                    ", max_m_per_expert=", params.max_m_per_expert);
        TORCH_CHECK(params.masked_m != nullptr,
                    "Masked gemm_impl requires masked_m to be non-null");
        TORCH_CHECK(params.expert_ids == nullptr,
                    "Masked gemm_impl requires expert_ids to be null");
    } else if constexpr (KernelTraits::KernelType == KernelMode::Contiguous) {
        TORCH_CHECK(params.expert_ids != nullptr,
                    "Contiguous gemm_impl requires expert_ids to be non-null");
        TORCH_CHECK(params.masked_m == nullptr,
                    "Contiguous gemm_impl requires masked_m to be null");
    } else if constexpr (KernelTraits::KernelType == KernelMode::Batch) {
        TORCH_CHECK(params.expert_ids == nullptr,
                    "Batch gemm_impl requires expert_ids to be null");
        TORCH_CHECK(params.max_m_per_expert > 0,
                    "Batch gemm_impl requires max_m_per_expert > 0");
        TORCH_CHECK(params.masked_m == nullptr,
                    "Batch gemm_impl requires masked_m to be null");
    }

    if constexpr (KernelTraits::KernelType == KernelMode::Masked) {
        if constexpr (KernelTraits::SwapAB) {
            TORCH_CHECK(params.n % KernelTraits::KBlockM == 0,
                        "Masked SwapAB gemm_impl requires N to be divisible by "
                        "KBlockM=",
                        KernelTraits::KBlockM, ", got ", params.n);
            TORCH_CHECK(
                params.max_m_per_expert % KernelTraits::KBlockN == 0,
                "Masked SwapAB gemm_impl requires max_m_per_expert to be "
                "divisible by KBlockN=",
                KernelTraits::KBlockN, ", got ", params.max_m_per_expert);
        } else {
            TORCH_CHECK(
                params.max_m_per_expert % KernelTraits::KBlockM == 0,
                "Masked gemm_impl requires max_m_per_expert to be divisible "
                "by KBlockM=",
                KernelTraits::KBlockM, ", got ", params.max_m_per_expert);
            if constexpr (KernelTraits::IsSfbUnaligned) {
                TORCH_CHECK(params.n % 128 == 0 && params.n >= 384,
                            "Masked gemm_impl requires N to be a multiple of "
                            "128 and >= 384 for KBlockN=",
                            KernelTraits::KBlockN, ", got ", params.n);
            } else {
                TORCH_CHECK(
                    params.n % KernelTraits::KBlockN == 0,
                    "Masked gemm_impl requires N to be divisible by KBlockN=",
                    KernelTraits::KBlockN, ", got ", params.n);
            }
        }
    } else {
        const int m_for_tiles =
            KernelTraits::KIsDense ? AlignSfM(params.m) : params.m;
        constexpr bool kBatchPartialM =
            KernelTraits::KernelType == KernelMode::Batch;
        constexpr bool kDenseSwapPartialM = KernelTraits::KIsDense &&
                                            KernelTraits::IsPairUmma &&
                                            !KernelTraits::KQuantD;
        if constexpr (KernelTraits::SwapAB) {
            TORCH_CHECK(
                params.n % KernelTraits::KBlockM == 0,
                "SwapAB gemm_impl requires N to be divisible by KBlockM=",
                KernelTraits::KBlockM, ", got ", params.n);
            TORCH_CHECK(
                m_for_tiles % KernelTraits::KBlockN == 0 || kBatchPartialM ||
                    kDenseSwapPartialM ||
                    (KernelTraits::KIsDense &&
                     params.m <= KernelTraits::KBlockN),
                "SwapAB gemm_impl requires M to be divisible by KBlockN=",
                KernelTraits::KBlockN, ", got ", params.m);
        } else {
            TORCH_CHECK(m_for_tiles % KernelTraits::KBlockM == 0 ||
                            kBatchPartialM ||
                            (KernelTraits::KDenseW8A8MXFP8 &&
                             params.m <= KernelTraits::KBlockM),
                        "gemm_impl requires M to be divisible by KBlockM=",
                        KernelTraits::KBlockM, ", got ", params.m);
            if constexpr (KernelTraits::IsSfbUnaligned) {
                TORCH_CHECK(params.n % 128 == 0 && params.n >= 384,
                            "gemm_impl requires N to be a multiple of 128 and "
                            ">= 384 for KBlockN=",
                            KernelTraits::KBlockN, ", got ", params.n);
            } else {
                TORCH_CHECK(params.n % KernelTraits::KBlockN == 0,
                            "gemm_impl requires N to be divisible by KBlockN=",
                            KernelTraits::KBlockN, ", got ", params.n);
            }
        }
    }
    TORCH_CHECK(params.k % KernelTraits::KBlockK == 0,
                "gemm_impl requires K to be divisible by KBlockK=",
                KernelTraits::KBlockK, ", got ", params.k);

    if constexpr (KernelTraits::KIsFP4) {
        TORCH_CHECK(params.k % 64 == 0,
                    "FP4 gemm_impl requires K to be divisible by 64, got ",
                    params.k);
    }
}

}  // namespace halops
