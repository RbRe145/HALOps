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

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>
#include <vector>

#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_prefill_permute_to_masked_gemm.cuh"
#include "kernel/gemm/prefill_permute_to_masked_gemm_config.cuh"

namespace halops {

inline bool IsFusedAlignedTo(const void* ptr, uintptr_t alignment) {
    return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
}

template <typename TorchT, typename CudaT, int TOP_K, bool BROADCAST_SCALE>
std::vector<torch::Tensor> PrefillPermuteToMaskedGemmDispatch(
    const torch::Tensor& x, const torch::Tensor& scale,
    const torch::Tensor& topk_ids, const int num_local_experts,
    const int max_token_num) {
    const int num_tokens = x.size(0);
    const int hidden = x.size(1);
    const int packed_hidden_scale = scale.size(1);
    const int topk = topk_ids.size(1);
    const int hidden_scale =
        BROADCAST_SCALE ? (packed_hidden_scale * 4) : (packed_hidden_scale / 4);
    TORCH_CHECK(hidden_scale > 0, "hidden_scale must be positive, got ",
                hidden_scale);
    const int kb_dim = hidden_scale * 4;

    const cudaStream_t stream = GetCurrentCUDAStream(x);

    auto permute_x =
        torch::empty({num_local_experts * max_token_num, hidden}, x.options());

    auto output_scale = torch::empty({num_local_experts, max_token_num, kb_dim},
                                     x.options().dtype(torch::kByte));

    auto permuted_indice_map =
        torch::empty({num_tokens, topk}, x.options().dtype(torch::kInt));
    auto token_nums_per_expert =
        torch::empty({num_local_experts, 1}, x.options().dtype(torch::kInt));

    HALOPS_CUDA_CHECK(cudaMemsetAsync(token_nums_per_expert.data_ptr<int32_t>(),
                                      0, num_local_experts * sizeof(int32_t),
                                      stream));
    HALOPS_CUDA_CHECK(cudaMemsetAsync(permuted_indice_map.data_ptr<int32_t>(),
                                      0xFF, num_tokens * topk * sizeof(int32_t),
                                      stream));

    TORCH_CHECK(IsFusedAlignedTo(output_scale.data_ptr<uint8_t>(),
                                 PrefillPermuteCfg::kAlignment),
                "output_scale buffer is not 128-byte aligned");

    if (num_tokens == 0) {
        return {permute_x, output_scale, permuted_indice_map,
                token_nums_per_expert};
    }

    int sm_count = GetSmCount();
    int max_blocks_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm,
        PrefillPermuteToMaskedGemmKernel<PrefillPermuteCfg, CudaT, TOP_K,
                                         BROADCAST_SCALE>,
        PrefillPermuteCfg::kBlockThreads, 0);
    int num_blocks = min(num_tokens, max_blocks_per_sm * sm_count);

    PrefillPermuteToMaskedGemmKernel<PrefillPermuteCfg, CudaT, TOP_K,
                                     BROADCAST_SCALE>
        <<<num_blocks, PrefillPermuteCfg::kBlockThreads, 0, stream>>>(
            reinterpret_cast<CudaT*>(permute_x.mutable_data_ptr<TorchT>()),
            output_scale.data_ptr<uint8_t>(),
            permuted_indice_map.data_ptr<int32_t>(),
            token_nums_per_expert.data_ptr<int32_t>(),
            reinterpret_cast<const CudaT*>(x.mutable_data_ptr<TorchT>()),
            BROADCAST_SCALE ? reinterpret_cast<const uint8_t*>(
                                  scale.mutable_data_ptr<int32_t>())
                            : scale.data_ptr<uint8_t>(),
            topk_ids.data_ptr<int64_t>(), num_tokens, hidden, hidden_scale,
            max_token_num, kb_dim);

    return {permute_x, output_scale, permuted_indice_map,
            token_nums_per_expert};
}

std::vector<torch::Tensor> PrefillPermuteToMaskedGemm(
    const torch::Tensor& x, const torch::Tensor& scale,
    const torch::Tensor& topk_ids, const int num_local_experts,
    const int max_token_num) {
    const CudaDeviceGuard device_guard(x.device());
    const bool broadcast_scale = (scale.scalar_type() != torch::kByte);
    TORCH_CHECK(scale.scalar_type() == torch::kInt ||
                    scale.scalar_type() == torch::kByte,
                "scale dtype must be int32 or uint8, but got ",
                scale.scalar_type());
    TORCH_CHECK(max_token_num >= 128, "max_token_num must be >= 128, but got ",
                max_token_num);
    TORCH_CHECK(max_token_num % 128 == 0,
                "max_token_num must be divisible by 128, but got ",
                max_token_num);

    const int topk = topk_ids.size(1);

#define DISPATCH_TOPK(TORCH_T, CUDA_T, TOPK_VAL, BS)                         \
    case TOPK_VAL:                                                           \
        return PrefillPermuteToMaskedGemmDispatch<TORCH_T, CUDA_T, TOPK_VAL, \
                                                  BS>(                       \
            x, scale, topk_ids, num_local_experts, max_token_num);

    auto dispatch_dtype = [&](auto bs_const) {
        constexpr bool BS = decltype(bs_const)::value;
        switch (x.scalar_type()) {
            case torch::kFloat8_e4m3fn: {
                using TorchFP8 = c10::Float8_e4m3fn;
                switch (topk) {
                    DISPATCH_TOPK(TorchFP8, __nv_fp8_e4m3, 4, BS)
                    DISPATCH_TOPK(TorchFP8, __nv_fp8_e4m3, 8, BS)
                    default:
                        TORCH_CHECK(
                            false,
                            "Unsupported topk value for FP8, must be 4 or 8");
                }
            }
            case torch::kBFloat16: {
                using TorchBF16 = c10::BFloat16;
                switch (topk) {
                    DISPATCH_TOPK(TorchBF16, __nv_bfloat16, 4, BS)
                    DISPATCH_TOPK(TorchBF16, __nv_bfloat16, 6, BS)
                    DISPATCH_TOPK(TorchBF16, __nv_bfloat16, 8, BS)
                    default:
                        TORCH_CHECK(false,
                                    "Unsupported topk value for BF16, must be "
                                    "4, 6, or 8");
                }
            }
            default:
                TORCH_CHECK(
                    false,
                    "Unsupported x dtype, must be float8_e4m3fn or bfloat16");
        }
    };

    if (broadcast_scale) {
        return dispatch_dtype(std::true_type{});
    } else {
        return dispatch_dtype(std::false_type{});
    }

#undef DISPATCH_TOPK
}

}  // namespace halops
