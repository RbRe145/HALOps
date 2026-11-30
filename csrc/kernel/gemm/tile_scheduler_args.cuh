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

#include <numeric>

#include "kernel/gemm/tile_scheduler_decl.cuh"

namespace halops {

template <typename KernelTraits>
typename TileScheduler<KernelTraits>::Params
TileScheduler<KernelTraits>::to_underlying_arguments(int m, int n,
                                                     int num_experts,
                                                     int max_m_per_expert,
                                                     int const* masked_m,
                                                     int const* expert_ids) {
    constexpr int kTileM = cute::size<0>(TileShape{});
    constexpr int kTileN = cute::size<1>(TileShape{});

    int tile_num_m = (m + kTileM - 1) / kTileM;
    int tile_num_n = (n + kTileN - 1) / kTileN;
    int ctm = (tile_num_m + kClusterMTiles - 1) / kClusterMTiles;
    int ctn = (tile_num_n + kClusterNTiles - 1) / kClusterNTiles;

    int expert_ctm, expert_ctn;
    int num_logical_experts;

    if constexpr (KernelTraits::KernelType == KernelMode::Masked) {
        num_logical_experts = num_experts;
        if constexpr (SwapAB) {
            expert_ctm = ctm;
            expert_ctn = ctn / num_experts;
        } else {
            expert_ctm = ctm / num_experts;
            expert_ctn = ctn;
        }
    } else {
        expert_ctm = ctm;
        expert_ctn = ctn;
        num_logical_experts = 1;
    }

    int S = 1;
    if constexpr (UseTileSwizzle) {
        int fast_dim = SwapAB ? expert_ctm : expert_ctn;
        int min_dim = expert_ctm < expert_ctn ? expert_ctm : expert_ctn;
        int cap = min_dim < 8 ? min_dim : 8;

        for (int s = cap; s >= 2; s--) {
            if (expert_ctn % s == 0 && expert_ctm % s == 0) {
                S = s;
                break;
            }
        }
        if (S == 1) {
            for (int s = cap; s >= 2; s--) {
                if (fast_dim % s == 0) {
                    S = s;
                    break;
                }
            }
        }
    }

    int blocks_m = (expert_ctm + S - 1) / S;
    int blocks_n = (expert_ctn + S - 1) / S;
    int tiles_per_expert = blocks_m * blocks_n * S * S;
    int total_tiles = num_logical_experts * tiles_per_expert;

    int divmod_blocks_divisor = SwapAB ? blocks_m : blocks_n;
    cutlass::FastDivmod divmod_tiles(tiles_per_expert);
    cutlass::FastDivmod divmod_ss(S * S);
    cutlass::FastDivmod divmod_blocks(divmod_blocks_divisor);
    cutlass::FastDivmod divmod_s(S);

    bool use_compact_sched = false;
    if (S == 1) {
        use_compact_sched = true;
    }
    int batch_period = 1;
    int batch_own_tiles = 0;
    if constexpr (KernelTraits::KActRowTma) {
        constexpr int kAlign = KernelTraits::KActRowAlign;
        batch_own_tiles =
            (max_m_per_expert + kAlign - std::gcd(max_m_per_expert, kAlign) +
             kExpertClusterRows - 1) /
            kExpertClusterRows;
    }
    int batch_valid_tiles = 0;
    if constexpr (IsBatch) {
        batch_period =
            kExpertClusterRows / std::gcd(max_m_per_expert, kExpertClusterRows);
        const int e = num_experts;
        const int before = batch_own_tiles > 0
                               ? e * batch_own_tiles
                               : e * max_m_per_expert / kExpertClusterRows + e -
                                     e / batch_period;
        batch_valid_tiles = before * (SwapAB ? expert_ctm : expert_ctn);
    }
    const float batch_per_tile =
        IsBatch ? static_cast<float>(kExpertClusterRows * batch_period) /
                      static_cast<float>(max_m_per_expert * batch_period +
                                         kExpertClusterRows * batch_period -
                                         kExpertClusterRows)
                : 0.f;

    return {m,
            n,
            num_experts,
            max_m_per_expert,
            masked_m,
            expert_ids,
            S,
            expert_ctm,
            expert_ctn,
            total_tiles,
            divmod_tiles,
            divmod_ss,
            divmod_blocks,
            divmod_s,
            use_compact_sched,
            batch_own_tiles,
            cutlass::FastDivmod(batch_period),
            cutlass::FastDivmod(SwapAB ? expert_ctm : expert_ctn),
            cutlass::FastDivmod(batch_own_tiles > 0 ? batch_own_tiles : 1),
            batch_valid_tiles,
            batch_per_tile};
}

}  // namespace halops
