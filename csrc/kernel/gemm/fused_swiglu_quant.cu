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

#include <algorithm>
#include <vector>

#include "kernel/gemm/fused_swiglu_quant_config.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_fused_swiglu_quant.cuh"

namespace halops {

inline int64_t compute_kb_dim(int64_t hidden_size, int quant_group_size) {
    int64_t sfatom_tile = 4 * quant_group_size;
    int64_t num_quant_groups = hidden_size / quant_group_size;
    if (quant_group_size == 16) {
        return num_quant_groups;
    }
    int64_t hidden_size_scale = hidden_size / sfatom_tile;
    int64_t n_scale = ceil_div_i64(hidden_size_scale, 4);
    return n_scale * 16;
}

std::vector<torch::Tensor> FusedSwigluQuant(
    const torch::Tensor& input, const torch::Tensor& token_nums_per_expert,
    const bool is_fp4) {
    const CudaDeviceGuard device_guard(input.device());
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16,
                "input dtype must be bfloat16");
    TORCH_CHECK(token_nums_per_expert.scalar_type() == torch::kInt32,
                "token_nums_per_expert dtype must be int32, got ",
                token_nums_per_expert.scalar_type());
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(token_nums_per_expert.is_cuda(),
                "token_nums_per_expert must be a CUDA tensor");
    TORCH_CHECK(input.device() == token_nums_per_expert.device(),
                "input and token_nums_per_expert must be on the same device, "
                "got ",
                input.device(), " and ", token_nums_per_expert.device());
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(token_nums_per_expert.is_contiguous(),
                "token_nums_per_expert must be contiguous");

    const int quant_group_size = is_fp4 ? 16 : 32;
    const int64_t group_num = token_nums_per_expert.size(0);
    const int64_t total_rows = input.size(0);
    TORCH_CHECK(input.dim() == 2,
                "input must be a 2D tensor of shape [E * M, 2 * hidden_size]");
    TORCH_CHECK(token_nums_per_expert.dim() == 1,
                "token_nums_per_expert must be a 1D tensor");
    TORCH_CHECK(group_num > 0, "token_nums_per_expert must not be empty");
    TORCH_CHECK(total_rows % group_num == 0,
                "input rows must be divisible by expert count, got rows=",
                total_rows, ", expert count=", group_num);
    TORCH_CHECK(input.size(1) % 2 == 0,
                "input hidden dimension must be even, got ", input.size(1));
    const int64_t expert_group_size = total_rows / group_num;
    const int64_t hidden_size = input.size(1) / 2;
    TORCH_CHECK(
        hidden_size % quant_group_size == 0,
        "hidden_size must be divisible by quant_group_size, got hidden_size=",
        hidden_size, ", quant_group_size=", quant_group_size);
    if (!is_fp4) {
        TORCH_CHECK(hidden_size % 128 == 0,
                    "FP8 path requires hidden_size divisible by 128, got ",
                    hidden_size);
    }
    const int64_t kb_dim = compute_kb_dim(hidden_size, quant_group_size);
    TORCH_CHECK(kb_dim % 4 == 0,
                "out_scale kb_dim must be divisible by 4, got ", kb_dim);
    const int64_t token_num = group_num * expert_group_size;

    const int64_t smem_required =
        static_cast<int64_t>(group_num + 1) * sizeof(int);
    TORCH_CHECK(smem_required <= 48 * 1024,
                "group_num too large: required smem=", smem_required,
                " bytes exceeds 48KB limit (group_num=", group_num, ")");

    const cudaStream_t stream = GetCurrentCUDAStream(input);

    torch::Tensor out_quant;
    if (quant_group_size == 16) {
        out_quant = torch::empty({total_rows, hidden_size / 2},
                                 input.options().dtype(torch::kByte));
    } else {
        out_quant = torch::empty({total_rows, hidden_size},
                                 input.options().dtype(torch::kFloat8_e4m3fn));
    }

    auto out_scale =
        torch::empty({total_rows, kb_dim}, input.options().dtype(torch::kByte));

    if (token_num == 0) {
        return {out_quant, out_scale};
    }

    int sm_count = GetSmCount();
    int blockx = std::min(static_cast<int64_t>(256), hidden_size / 128 * 32);
    blockx = std::max(blockx, 32);
    int gridx =
        std::min(static_cast<int64_t>(sm_count * SwigluQuantPlan::kBlocksPerSm),
                 token_num);
    int smem_bytes = (group_num + 1) * sizeof(int);

    using InputT = c10::BFloat16;

    void* quant_data;
    if (quant_group_size == 16) {
        quant_data = static_cast<void*>(out_quant.data_ptr<uint8_t>());
    } else {
        quant_data =
            static_cast<void*>(out_quant.data_ptr<c10::Float8_e4m3fn>());
    }

    if (quant_group_size == 16) {
        FusedSwigluQuantKernel<SwigluQuantCfg<InputT, 16>>
            <<<gridx, blockx, smem_bytes, stream>>>(
                input.data_ptr<InputT>(), token_nums_per_expert.data_ptr<int>(),
                quant_data, out_scale.data_ptr<uint8_t>(), group_num,
                expert_group_size, hidden_size, kb_dim);
    } else {
        FusedSwigluQuantKernel<SwigluQuantCfg<InputT, 32>>
            <<<gridx, blockx, smem_bytes, stream>>>(
                input.data_ptr<InputT>(), token_nums_per_expert.data_ptr<int>(),
                quant_data, out_scale.data_ptr<uint8_t>(), group_num,
                expert_group_size, hidden_size, kb_dim);
    }

    HALOPS_CUDA_CHECK(cudaGetLastError());
    return {out_quant, out_scale};
}

}  // namespace halops
