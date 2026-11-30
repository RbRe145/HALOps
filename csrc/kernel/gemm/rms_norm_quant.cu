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
#include <cuda_runtime.h>

#include <vector>

#include "common/mx_quant.cuh"
#include "common/pdl.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_rms_norm_quant.cuh"
#include "kernel/gemm/rms_norm_quant_config.cuh"

namespace halops {

std::vector<torch::Tensor> RmsNormQuant(const torch::Tensor& input,
                                        const torch::Tensor& weight,
                                        const double eps,
                                        const bool use_swizzle,
                                        const bool use_pdl) {
    const CudaDeviceGuard device_guard(input.device());
    TORCH_CHECK(input.dim() == 2 && input.scalar_type() == torch::kBFloat16,
                "input must be a 2D bfloat16 tensor [M, K]");
    const int m = input.size(0);
    const int k = input.size(1);
    CheckRowsVecAligned(input, "input");
    const int kb_dim = k / mxfp8::kGroup;
    TORCH_CHECK(k % (mxfp8::kGroup * mxfp8::kAtomCols) == 0 &&
                    kb_dim <= RmsNormQuantCfg::kMaxThreads,
                "K must be a multiple of 128 and at most ",
                RmsNormQuantCfg::kMaxThreads * mxfp8::kGroup, ", got ", k);
    TORCH_CHECK(weight.dim() == 1 && weight.size(0) == k &&
                    weight.scalar_type() == torch::kBFloat16 &&
                    weight.is_contiguous(),
                "weight must be a contiguous bfloat16 [K] tensor");
    const int m_sf = use_swizzle ? AlignSfM(m) : m;
    torch::Tensor q =
        torch::empty({m, k}, input.options().dtype(torch::kFloat8_e4m3fn));
    torch::Tensor sf =
        torch::empty({m_sf, kb_dim}, input.options().dtype(torch::kByte));
    if (m_sf == 0) {
        return {q, sf};
    }
    const int threads = cute::round_up(kb_dim, int{cutlass::NumThreadsPerWarp});
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(input.data_ptr());
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
    auto* q_ptr = reinterpret_cast<uint8_t*>(q.data_ptr());
    auto* sf_ptr = sf.data_ptr<uint8_t>();
    const cudaStream_t stream = GetCurrentCUDAStream(input);
    const auto kernel = use_swizzle
                            ? rms_norm_quant_kernel<RmsNormQuantCfg, true>
                            : rms_norm_quant_kernel<RmsNormQuantCfg, false>;
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
        kernel, m_sf, threads, kNoCluster, 0, stream, use_pdl, x,
        input.stride(0), w, static_cast<float>(eps), m, k, q_ptr, sf_ptr));
    return {q, sf};
}

}  // namespace halops
