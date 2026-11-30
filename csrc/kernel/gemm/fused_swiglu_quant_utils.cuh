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

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include "common/mx_quant.cuh"

namespace halops {

/// Vector of Size elements of T aligned to its full width, for 128-bit access.
template <typename T, int Size>
struct alignas(sizeof(T) * Size) AlignedVector {
    T val[Size];
    __host__ __device__ T& operator[](int i) { return val[i]; }
    __host__ __device__ const T& operator[](int i) const { return val[i]; }
};

template <typename T, int Size>
__device__ __forceinline__ void Load(const T* addr,
                                     AlignedVector<T, Size>* vec) {
    *vec = *reinterpret_cast<const AlignedVector<T, Size>*>(addr);
}

template <typename T, int Size>
__device__ __forceinline__ void Store(const AlignedVector<T, Size>& vec,
                                      T* addr) {
    *reinterpret_cast<AlignedVector<T, Size>*>(addr) = vec;
}

__host__ __device__ __forceinline__ int64_t ceil_div_i64(int64_t x, int64_t y) {
    return (x + y - 1) / y;
}

}  // namespace halops
