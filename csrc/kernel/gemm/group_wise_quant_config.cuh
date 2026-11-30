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
#include <cuda_fp16.h>

#include <cstdint>

namespace halops {

/** Quantization mode of group_wise_quant. */
enum class QuantMode : int32_t {
    W8A8MXFP8 = 0,
    W4A4MXFP4 = 1,
    W4A4NVFP4 = 2,
};

/** FP4 E2M1 data format and the float bit patterns of its tie handling. */
struct GroupWiseQuantFormat {
    static constexpr int kMxGroupSize = 32;
    static constexpr int kNvGroupSize = 16;
    static constexpr float kFp4Max = 6.0f;
    static constexpr uint32_t kAbsMask = 0x7fffffffu;
    static constexpr uint32_t kTieBase = 0x3fa00000u;
    static constexpr uint32_t kTieIgnoreBits = 0x01800000u;
    static constexpr uint32_t kTieQuarter = 0x3e800000u;
};

constexpr bool IsFp4(QuantMode mode) { return mode != QuantMode::W8A8MXFP8; }

constexpr int GroupSize(QuantMode mode) {
    return mode == QuantMode::W4A4NVFP4 ? GroupWiseQuantFormat::kNvGroupSize
                                        : GroupWiseQuantFormat::kMxGroupSize;
}

/** Per-mode constants read by the group_wise_quant kernel. */
template <QuantMode MODE>
struct GroupWiseQuantCfg : GroupWiseQuantFormat {
    static constexpr int kGroupSize = GroupSize(MODE);
    static_assert(kGroupSize == kNvGroupSize || kGroupSize == kMxGroupSize,
                  "Only GROUP_SIZE=16 or 32 is supported");
};

template <typename T>
struct TypeTraits;

template <>
struct TypeTraits<__nv_bfloat16> {
    static __device__ __forceinline__ float to_float(const __nv_bfloat16& val) {
        return __bfloat162float(val);
    }
    static constexpr int elem_per_float4 = 8;
};

template <>
struct TypeTraits<__half> {
    static __device__ __forceinline__ float to_float(const __half& val) {
        return __half2float(val);
    }
    static constexpr int elem_per_float4 = 8;
};

}  // namespace halops
