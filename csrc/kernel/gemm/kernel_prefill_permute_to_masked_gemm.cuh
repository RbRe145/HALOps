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

#include <cuda_runtime.h>
#include <stdint.h>

namespace halops {

template <class C, typename T, int TOP_K, bool BROADCAST_SCALE = true>
__global__ void __launch_bounds__(C::kBlockThreads, C::kMinBlocksPerSm)
    PrefillPermuteToMaskedGemmKernel(
        T* __restrict__ permute_x, uint8_t* __restrict__ output_scale,
        int32_t* __restrict__ permuted_indice_map,
        int32_t* __restrict__ token_nums_per_expert, const T* __restrict__ x,
        const uint8_t* __restrict__ scale, const int64_t* __restrict__ topk_ids,
        const int num_tokens, const int hidden, const int hidden_scale,
        const int max_tokens_per_expert, const int kb_dim) {
    __shared__ int64_t smem_x_dst_base[TOP_K];
    __shared__ int64_t smem_scale_e_off[TOP_K];
    __shared__ int64_t smem_tile_base[TOP_K];
    __shared__ int smem_lane[TOP_K];

    const int tidx = threadIdx.x;
    const int x_num_vecs = hidden * static_cast<int>(sizeof(T)) / C::kVecBytes;

    for (int token_idx = blockIdx.x; token_idx < num_tokens;
         token_idx += gridDim.x) {
        if (tidx < TOP_K) {
            int slot = tidx;
            int64_t eidx = topk_ids[token_idx * TOP_K + slot];
            if (eidx != -1) {
                int32_t off = atomicAdd(&token_nums_per_expert[eidx], 1);
                permuted_indice_map[token_idx * TOP_K + slot] =
                    static_cast<int32_t>(eidx * max_tokens_per_expert + off);
                smem_x_dst_base[slot] = (eidx * max_tokens_per_expert + off) *
                                        static_cast<int64_t>(hidden);
                smem_scale_e_off[slot] =
                    eidx * static_cast<int64_t>(max_tokens_per_expert) * kb_dim;
                int n_tile = off / C::kTileTokens;
                int pos = off % C::kTileTokens;
                smem_tile_base[slot] = static_cast<int64_t>(n_tile) *
                                       hidden_scale * C::kSfAtomBytes;
                smem_lane[slot] =
                    C::kSfCols * (pos % C::kLaneGroup) + pos / C::kLaneGroup;
            } else {
                smem_x_dst_base[slot] = -1;
            }
        }
        __syncthreads();

        int valid_mask = 0;
#pragma unroll
        for (int slot = 0; slot < TOP_K; slot++) {
            if (smem_x_dst_base[slot] != -1) {
                valid_mask |= (1 << slot);
            }
        }
        if (valid_mask == 0) continue;

        const uint4* src_x = reinterpret_cast<const uint4*>(
            x + static_cast<int64_t>(token_idx) * hidden);

        for (int v = tidx; v < x_num_vecs; v += C::kBlockThreads) {
            uint4 data = src_x[v];
#pragma unroll
            for (int slot = 0; slot < TOP_K; slot++) {
                if (valid_mask & (1 << slot)) {
                    reinterpret_cast<uint4*>(permute_x +
                                             smem_x_dst_base[slot])[v] = data;
                }
            }
        }

        const uint8_t* src_scale_base =
            scale + static_cast<int64_t>(token_idx) * hidden_scale *
                        (BROADCAST_SCALE ? 1 : C::kSfWordBytes);

        const int TOTAL_SCALE_OPS = hidden_scale;

        for (int idx = tidx; idx < TOTAL_SCALE_OPS * TOP_K;
             idx += C::kBlockThreads) {
            int slot = idx / TOTAL_SCALE_OPS;
            int rem = idx % TOTAL_SCALE_OPS;
            int s = rem / C::kSfCols;
            int b = rem % C::kSfCols;

            if (!(valid_mask & (1 << slot))) continue;

            uint32_t expanded;
            if constexpr (BROADCAST_SCALE) {
                uint8_t val = src_scale_base[rem];
                expanded = static_cast<uint32_t>(val) * C::kByteReplicate;
            } else {
                expanded =
                    reinterpret_cast<const uint32_t*>(src_scale_base)[rem];
            }

            int64_t s_offset = static_cast<int64_t>(s) << C::kSfBlockShift;
            int64_t block_base =
                smem_scale_e_off[slot] + smem_tile_base[slot] + s_offset;
            uint32_t* addr =
                reinterpret_cast<uint32_t*>(output_scale + block_base) +
                b * C::kTileTokens + smem_lane[slot];
            asm volatile("st.global.cg.b32 [%0], %1;" ::"l"(addr),
                         "r"(expanded));
        }
        __syncthreads();
    }
}

}  // namespace halops
