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

#include "common/mx_quant.cuh"
#include "kernel/gemm/utils.cuh"

namespace halops {

struct GemmParams {
    void *__restrict__ ptr_a = nullptr;
    void *__restrict__ ptr_b = nullptr;
    void *__restrict__ ptr_c = nullptr;
    void *__restrict__ ptr_d = nullptr;
    void *__restrict__ ptr_sfa = nullptr;
    void *__restrict__ ptr_sfb = nullptr;
    float const *ptr_alpha = nullptr;
    int m = 0;
    int n = 0;
    int k = 0;
    int num_experts = 1;
    int max_m_per_expert = 0;
    int *__restrict__ masked_m = nullptr;
    int *__restrict__ expert_ids = nullptr;
    bool use_pdl = false;
    void *__restrict__ ptr_sfd = nullptr;
    void const *__restrict__ ptr_gate = nullptr;
    int64_t gate_ld = 0;
    SituCoef situ;
};

template <class AccTensor, class SfaTensor, class SfbTensor>
struct TmemStorage {
    AccTensor tmem_accumulators;
    SfaTensor tmem_SFA;
    SfbTensor tmem_SFB;
};

}  // namespace halops
