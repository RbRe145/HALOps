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

#include "kernel/gemm/epilogue.cuh"

namespace halops {

template <typename KernelTraits>
typename CollectiveEpilogue<KernelTraits>::Params
CollectiveEpilogue<KernelTraits>::to_underlying_arguments(
    Arguments const& args) {
    const int m = args.m;
    const int n = args.n;
    const int num_experts = args.num_experts;

    auto stride_c = cute::make_stride(cute::_0{}, cute::_1{}, n);
    cute::Layout layout_c =
        cute::make_layout(cute::make_shape(m, n, num_experts),
                          cute::append<3>(stride_c, cute::_0{}));
    cute::Tensor tensor_c =
        cute::make_tensor(cute::make_gmem_ptr(args.ptr_c), layout_c);

    TMALoad_C tma_load_c =
        cute::make_tma_atom(CopyOpG2S_Bias{}, tensor_c, SmemLayoutStageC{},
                            EpilogueTile{}, cute::_1{});

    const bool batch = KernelTraits::KernelType == KernelMode::Batch;
    const int64_t q_n = n / KAccColsPerOut;
    const int64_t rows = batch ? args.rows_per_batch : m;
    const int64_t d_ld = batch ? num_experts * q_n : q_n;
    cute::TmaDescriptor d_desc{};
    if constexpr (KQuantD && !SwapAB) {
        EncodeTmaDesc<3>(
            &d_desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, args.ptr_d,
            {static_cast<cuuint64_t>(q_n), static_cast<cuuint64_t>(rows),
             batch ? static_cast<cuuint64_t>(num_experts) : 1u},
            {static_cast<cuuint64_t>(d_ld),
             static_cast<cuuint64_t>(batch ? q_n : rows * q_n)},
            {mxfp8::kGroup, static_cast<cuuint32_t>(KTileRows), 1},
            CU_TENSOR_MAP_SWIZZLE_32B, "quantized D",
            CU_TENSOR_MAP_L2_PROMOTION_NONE);
    }
    return {tma_load_c,
            m,
            n,
            num_experts,
            args.ptr_d,
            args.ptr_alpha,
            args.ptr_sfd,
            args.ptr_gate,
            d_desc,
            args.situ,
            args.ptr_c,
            d_ld,
            args.gate_ld};
}

}  // namespace halops
