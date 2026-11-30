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
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <string>

#include "common/mx_quant.cuh"
#include "common/pdl.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/group_wise_quant_config.cuh"
#include "kernel/gemm/kernel_group_wise_quant.cuh"

namespace halops {

QuantMode ParseQuantMode(const std::string& mode) {
    TORCH_CHECK(
        mode == "w8a8-mxfp8" || mode == "w4a4-mxfp4" || mode == "w4a4-nvfp4",
        "Unsupported quantization mode: ", mode,
        ". Expected 'w8a8-mxfp8', 'w4a4-mxfp4' or 'w4a4-nvfp4'.");
    if (mode == "w8a8-mxfp8") {
        return QuantMode::W8A8MXFP8;
    }
    if (mode == "w4a4-mxfp4") {
        return QuantMode::W4A4MXFP4;
    }
    return QuantMode::W4A4NVFP4;
}

template <typename T, QuantMode MODE, bool USE_SWIZZLE, bool USE_PDL>
void LaunchQuantKernel(const T* input, int64_t ld, void* output_quant,
                       void* output_sf, int m, int k, int kb_dim, int grid_dim,
                       int block_dim, cudaStream_t stream) {
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
        group_wise_quant_kernel<T, MODE, USE_SWIZZLE, USE_PDL>, grid_dim,
        block_dim, kNoCluster, 0, stream, USE_PDL, input, ld, output_quant,
        output_sf, m, k, kb_dim));
}

template <typename T, QuantMode MODE, bool USE_SWIZZLE>
void LaunchGroupWiseQuantForSwizzle(const T* input, int64_t ld,
                                    void* output_quant, void* output_sf, int m,
                                    int k, int kb_dim, int grid_dim,
                                    int block_dim, cudaStream_t stream,
                                    bool use_pdl) {
    if (use_pdl) {
        LaunchQuantKernel<T, MODE, USE_SWIZZLE, true>(
            input, ld, output_quant, output_sf, m, k, kb_dim, grid_dim,
            block_dim, stream);
    } else {
        LaunchQuantKernel<T, MODE, USE_SWIZZLE, false>(
            input, ld, output_quant, output_sf, m, k, kb_dim, grid_dim,
            block_dim, stream);
    }
}

template <typename T, QuantMode MODE>
void LaunchGroupWiseQuant(const T* input, int64_t ld, void* output_quant,
                          void* output_sf, int m, int k, int kb_dim,
                          bool use_swizzle, int grid_dim, int block_dim,
                          cudaStream_t stream, bool use_pdl) {
    if (use_swizzle) {
        LaunchGroupWiseQuantForSwizzle<T, MODE, true>(
            input, ld, output_quant, output_sf, m, k, kb_dim, grid_dim,
            block_dim, stream, use_pdl);
    } else {
        LaunchGroupWiseQuantForSwizzle<T, MODE, false>(
            input, ld, output_quant, output_sf, m, k, kb_dim, grid_dim,
            block_dim, stream, use_pdl);
    }
}

template <typename T>
void LaunchGroupWiseQuantForMode(const T* input, int64_t ld, void* output_quant,
                                 void* output_sf, int m, int k, int kb_dim,
                                 QuantMode mode, bool use_swizzle, int grid_dim,
                                 int block_dim, cudaStream_t stream,
                                 bool use_pdl) {
    if (mode == QuantMode::W8A8MXFP8) {
        LaunchGroupWiseQuant<T, QuantMode::W8A8MXFP8>(
            input, ld, output_quant, output_sf, m, k, kb_dim, use_swizzle,
            grid_dim, block_dim, stream, use_pdl);
    } else if (mode == QuantMode::W4A4MXFP4) {
        LaunchGroupWiseQuant<T, QuantMode::W4A4MXFP4>(
            input, ld, output_quant, output_sf, m, k, kb_dim, use_swizzle,
            grid_dim, block_dim, stream, use_pdl);
    } else {
        LaunchGroupWiseQuant<T, QuantMode::W4A4NVFP4>(
            input, ld, output_quant, output_sf, m, k, kb_dim, use_swizzle,
            grid_dim, block_dim, stream, use_pdl);
    }
}

std::vector<torch::Tensor> GroupWiseQuant(
    const torch::Tensor& input, const std::string& mode, const bool use_swizzle,
    const bool use_pdl, const std::optional<torch::Tensor>& output_quant_opt,
    const std::optional<torch::Tensor>& output_sf_opt) {
    const CudaDeviceGuard device_guard(input.device());
    TORCH_CHECK(input.dim() == 2, "input must be a 2D tensor of shape [m, k]");
    TORCH_CHECK(input.scalar_type() == torch::kBFloat16 ||
                    input.scalar_type() == torch::kHalf,
                "input dtype must be bfloat16 or float16");
    CheckRowsVecAligned(input, "input");
    const QuantMode quant_mode = ParseQuantMode(mode);
    const int group_size = GroupSize(quant_mode);

    const int m = static_cast<int>(input.size(0));
    const int k = static_cast<int>(input.size(1));
    const int kb_dim = k / group_size;

    TORCH_CHECK(k % group_size == 0,
                "k must be divisible by the quantization group size (",
                group_size, ") for mode ", mode, ", got k=", k);
    if (use_swizzle) {
        TORCH_CHECK(kb_dim % 4 == 0,
                    "scale kb_dim must be divisible by 4 for CUTLASS SfAtom "
                    "layout, got ",
                    kb_dim);
    }

    const int m_sf = use_swizzle ? AlignSfM(m) : m;

    const auto quant_dtype =
        IsFp4(quant_mode) ? torch::kByte : torch::kFloat8_e4m3fn;
    const int quant_k = IsFp4(quant_mode) ? k / 2 : k;
    torch::Tensor output_quant =
        output_quant_opt.has_value()
            ? *output_quant_opt
            : torch::empty({m, quant_k}, input.options().dtype(quant_dtype));
    torch::Tensor output_sf =
        output_sf_opt.has_value()
            ? *output_sf_opt
            : torch::empty({m_sf, kb_dim}, input.options().dtype(torch::kByte));
    TORCH_CHECK(output_quant.is_contiguous() &&
                    output_quant.scalar_type() == quant_dtype &&
                    output_quant.numel() == int64_t(m) * quant_k,
                "output_quant must be a contiguous [", m, ", ", quant_k,
                "] tensor of the mode's dtype");
    TORCH_CHECK(output_sf.is_contiguous() &&
                    output_sf.scalar_type() == torch::kByte &&
                    output_sf.numel() == int64_t(m_sf) * kb_dim,
                "output_sf must be a contiguous uint8 tensor of ", m_sf, " x ",
                kb_dim, " elements");

    const int total_groups = m_sf * kb_dim;
    const int block_dim = 128;
    const int grid_dim = max((total_groups + block_dim - 1) / block_dim, 1);
    void* quant_data = output_quant.data_ptr();
    auto* sf_data = output_sf.data_ptr<uint8_t>();
    const int64_t ld = input.stride(0);

    const cudaStream_t stream = GetCurrentCUDAStream(input);
    if (input.scalar_type() == torch::kBFloat16) {
        const auto* input_ptr = reinterpret_cast<const __nv_bfloat16*>(
            input.mutable_data_ptr<c10::BFloat16>());
        LaunchGroupWiseQuantForMode<__nv_bfloat16>(
            input_ptr, ld, quant_data, sf_data, m, k, kb_dim, quant_mode,
            use_swizzle, grid_dim, block_dim, stream, use_pdl);
    } else {
        const auto* input_ptr = reinterpret_cast<const __half*>(
            input.mutable_data_ptr<c10::Half>());
        LaunchGroupWiseQuantForMode<__half>(
            input_ptr, ld, quant_data, sf_data, m, k, kb_dim, quant_mode,
            use_swizzle, grid_dim, block_dim, stream, use_pdl);
    }

    return {output_quant, output_sf};
}

}  // namespace halops
