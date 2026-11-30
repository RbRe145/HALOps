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

#include "kernel/gemm/epilogue.cuh"

namespace halops {

template <typename KernelTraits>
CUTLASS_DEVICE void CollectiveEpilogue<KernelTraits>::load_c(
    Params const& epilogue_params, BiasPipeline& bias_pipeline,
    SharedStorage& shared_storage, TileScheduler<KernelTraits>& scheduler) {
    auto tx_in_warp = threadIdx.x % cutlass::NumThreadsPerWarp;

    int block_rank_in_cluster = cute::block_rank_in_cluster();

    cute::Layout cluster_layout_vmnk =
        cute::tiled_divide(cute::make_layout(ClusterShape_MNK{}),
                           cute::make_tile(typename TiledMma::AtomThrID{}));
    auto cta_coord_vmnk =
        cluster_layout_vmnk.get_flat_coord(block_rank_in_cluster);
    int cta_v = cute::get<0>(cta_coord_vmnk);

    cute::Tensor mC =
        epilogue_params.tma_load_c.get_tma_tensor(cute::make_shape(
            epilogue_params.m, epilogue_params.n, epilogue_params.num_experts));
    cute::Tensor gC = cute::local_tile(
        mC, EpilogueTile{}, cute::make_coord(cute::_, cute::_, cute::_));

    cute::Tensor sC = shared_storage.tensor_sC();

    auto [tma_gC, tma_sC] = cute::tma_partition(epilogue_params.tma_load_c,
                                                cute::group_modes<0, 2>(sC),
                                                cute::group_modes<0, 2>(gC));

    BiasPipelineState bias_pipe_producer_state =
        cutlass::make_producer_start_state<BiasPipeline>();

    while (scheduler.is_valid()) {
        uint32_t m_idx = scheduler.m_idx();
        uint32_t n_idx = scheduler.n_idx();
        uint32_t expert_idx = scheduler.expert_idx();

        uint32_t epi_m_idx = m_idx * KNumCTA + cta_v;

        bias_pipeline.producer_acquire(bias_pipe_producer_state);

        if (tx_in_warp == 0) {
            bias_pipeline.producer_expect_transaction(bias_pipe_producer_state);

            uint32_t stage_idx = bias_pipe_producer_state.index();
            cute::copy(epilogue_params.tma_load_c.with(
                           *bias_pipeline.producer_get_barrier(
                               bias_pipe_producer_state),
                           uint16_t{KMcastMaskC}),
                       tma_gC(cute::_, epi_m_idx, n_idx, expert_idx),
                       tma_sC(cute::_, stage_idx));

            bias_pipeline.producer_commit(bias_pipe_producer_state);
        }

        ++bias_pipe_producer_state;
        scheduler.advance();
    }

    bias_pipeline.producer_tail(bias_pipe_producer_state);
}

template <typename KernelTraits>
template <class TiledR2G, class Src, class Dst, class Coords>
CUTLASS_DEVICE void CollectiveEpilogue<KernelTraits>::store_rows(
    TiledR2G const& tiled_r2g, Src const& src, Dst dst, Coords const& coords,
    TileRows const& rows) {
    if constexpr (SwapAB) {
        auto store_one = [&](uint32_t v_id) {
            auto* addr = (TypeD*)&dst(v_id);
            auto val = src[v_id];
            asm volatile("st.global.L1::no_allocate.b16 [%0], %1;"
                         :
                         : "l"(addr), "h"(*(uint16_t*)&val));
        };
        if (rows.full) {
            CUTLASS_PRAGMA_UNROLL
            for (uint32_t v_id = 0; v_id < cute::size(src); ++v_id) {
                store_one(v_id);
            }
        } else {
            CUTLASS_PRAGMA_UNROLL
            for (uint32_t v_id = 0; v_id < cute::size(src); ++v_id) {
                const size_t row = cute::get<1>(coords(v_id));
                if (row >= rows.lo && row < rows.hi) {
                    store_one(v_id);
                }
            }
        }
    } else if (rows.full) {
        cute::copy(tiled_r2g, src, dst);
    } else {
        auto pred = cute::make_tensor<bool>(cute::shape(src));
        CUTLASS_PRAGMA_UNROLL
        for (uint32_t v_id = 0; v_id < cute::size(src); ++v_id) {
            const size_t row = cute::get<0>(coords(v_id));
            pred(v_id) = row >= rows.lo && row < rows.hi;
        }
        cute::copy_if(tiled_r2g, pred, src, dst);
    }
}

template <typename KernelTraits>
CUTLASS_DEVICE void CollectiveEpilogue<KernelTraits>::overlap_arrive(
    SharedStorage& shared_storage, int cta_v, int warp_group_idx) {
    constexpr int overlap_bar_threads =
        cutlass::NumThreadsPerWarpGroup + cutlass::NumThreadsPerWarp;
    if (KNumCTA == 1 || cta_v == 0) {
        cutlass::arch::NamedBarrier::arrive(overlap_bar_threads, 0);
    } else {
        cutlass::arch::NamedBarrier wg_barrier(cutlass::NumThreadsPerWarpGroup,
                                               1);
        wg_barrier.arrive_and_wait();
        if (threadIdx.x == warp_group_idx * cutlass::NumThreadsPerWarpGroup) {
            cutlass::arch::ClusterBarrier::arrive(
                &shared_storage.overlap_cluster_bar,
                cute::block_rank_in_cluster() - cta_v, true);
        }
    }
}

}  // namespace halops
