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

#include <vector>

#include "common/activation.cuh"
#include "common/cuda_utils.h"
#include "common/mx_quant.cuh"
#include "common/pdl.cuh"
#include "kernel/gemm/kernel_sigmoid_gate_mul_group_quant.cuh"
#include "kernel/gemm/sigmoid_gate_config.cuh"

namespace halops {

std::vector<torch::Tensor> SigmoidGateMulGroupQuant(const torch::Tensor& o,
                                                    const torch::Tensor& gate,
                                                    const bool use_pdl) {
    const CudaDeviceGuard device_guard(o.device());
    TORCH_CHECK(o.dim() == 2 && o.scalar_type() == torch::kBFloat16 &&
                    gate.scalar_type() == torch::kBFloat16 &&
                    gate.sizes().equals(o.sizes()),
                "o and gate must be bfloat16 tensors of one [T, hidden] shape");
    CheckRowsVecAligned(o, "o");
    CheckRowsVecAligned(gate, "gate");
    const int64_t num_tokens = o.size(0), hidden = o.size(1);
    TORCH_CHECK(hidden % mxfp8::kGroup == 0, "hidden must be a multiple of ",
                mxfp8::kGroup, ", got ", hidden);
    const int row_vecs = hidden / SigmoidGateQuantConfig::kVec;
    const int num_vecs = num_tokens * row_vecs;
    torch::Tensor q = torch::empty({num_tokens, hidden},
                                   o.options().dtype(torch::kFloat8_e4m3fn));
    torch::Tensor sf = torch::empty({num_tokens, hidden / mxfp8::kGroup},
                                    o.options().dtype(torch::kByte));
    if (num_vecs == 0) return {q, sf};
    HALOPS_CUDA_CHECK(LaunchKernelWithPdl(
        sigmoid_gate_mul_group_quant_kernel<SigmoidGateQuantConfig>,
        dim3(cute::ceil_div(num_vecs, SigmoidGateQuantConfig::kBlock)),
        dim3(SigmoidGateQuantConfig::kBlock), kNoCluster, 0,
        GetCurrentCUDAStream(o), use_pdl,
        reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()), o.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), gate.stride(0),
        reinterpret_cast<uint2*>(q.data_ptr()), sf.data_ptr<uint8_t>(),
        num_vecs, row_vecs));
    return {q, sf};
}

}  // namespace halops
