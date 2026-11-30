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

#include "kernel/gemm/mainloop_decl.cuh"

namespace halops {

template <typename KernelTraits>
template <class TmemStorage>
CUTLASS_DEVICE void CollectiveMainloop<KernelTraits>::mma(
    Params const& mainloop_params, MainloopPipeline& mainloop_pipeline,
    AccumulatorPipeline& accumulator_pipeline, SharedStorage& shared_storage,
    TmemStorage& tmem_storage, TiledMma& tiled_mma,
    TileScheduler<KernelTraits>& scheduler) {
    bool select_thr = cute::elect_one_sync();

    uint32_t tile_num_k =
        cute::ceil_div(mainloop_params.k, cute::size<2>(TileShape{}));
    uint32_t iter_k = KernelTraits::kItersK;

    int block_rank_in_cluster = cute::block_rank_in_cluster();

    cute::ThrMMA cta_mma = tiled_mma.get_slice(block_rank_in_cluster);

    uint32_t prologue_stage_idx = 0;
    uint32_t epilogue_stage_idx = 0;
    [[maybe_unused]] int overlap_phase = 0;
    cute::Tensor cta_sA = shared_storage.tensor_sA();
    cute::Tensor cta_sB = shared_storage.tensor_sB();

    cute::Tensor tile_rA = cta_mma.make_fragment_A(cta_sA);
    cute::Tensor tile_rB = cta_mma.make_fragment_B(cta_sB);

    cute::Tensor smem_SFA = shared_storage.tensor_sSFA();
    cute::Tensor smem_SFB = shared_storage.tensor_sSFB();
    auto smem_SFA_compact = cute::make_tensor(
        smem_SFA.data(), cute::filter_zeros(smem_SFA.layout()));
    auto smem_SFB_compact = cute::make_tensor(
        smem_SFB.data(), cute::filter_zeros(smem_SFB.layout()));

    cute::Tensor tmem_accumulators = tmem_storage.tmem_accumulators;
    cute::Tensor tmem_SFA = tmem_storage.tmem_SFA;
    cute::Tensor tmem_SFB = tmem_storage.tmem_SFB;
    auto tmem_SFA_compact = cute::make_tensor(
        tmem_SFA.data(), cute::filter_zeros(tmem_SFA.layout()));
    auto tmem_SFB_compact = cute::make_tensor(
        tmem_SFB.data(), cute::filter_zeros(tmem_SFB.layout()));
    using AtomThrID = typename TiledMma::AtomThrID;

    auto tiled_copy_s2t_SFA =
        cute::make_utccp_copy(UtccpOp{}, tmem_SFA_compact);
    auto tiled_copy_s2t_SFB =
        cute::make_utccp_copy(UtccpOp{}, tmem_SFB_compact);

    auto thr_copy_s2t_SFA = tiled_copy_s2t_SFA.get_slice(0);
    auto thr_sSFA_s2t_ = thr_copy_s2t_SFA.partition_S(smem_SFA_compact);
    auto thr_sSFA_s2t =
        cute::get_utccp_smem_desc_tensor<UtccpOp>(thr_sSFA_s2t_);
    auto thr_tSFA_s2t = thr_copy_s2t_SFA.partition_D(tmem_SFA_compact);

    auto thr_copy_s2t_SFB = tiled_copy_s2t_SFB.get_slice(0);
    auto thr_sSFB_s2t_ = thr_copy_s2t_SFB.partition_S(smem_SFB_compact);
    auto thr_sSFB_s2t =
        cute::get_utccp_smem_desc_tensor<UtccpOp>(thr_sSFB_s2t_);
    auto thr_tSFB_s2t = thr_copy_s2t_SFB.partition_D(tmem_SFB_compact);

    MainloopPipelineState mainloop_pipe_consumer_state;
    AccumulatorPipelineState accumulator_pipe_producer_state =
        cutlass::make_producer_start_state<AccumulatorPipeline>();

    bool next_tile_ready = false;

    while (scheduler.is_valid()) {
        if (!next_tile_ready) {
            accumulator_pipeline.producer_acquire(
                accumulator_pipe_producer_state);
        }
        epilogue_stage_idx = accumulator_pipe_producer_state.index();

        int n_idx = scheduler.n_idx();
        [[maybe_unused]] uint32_t sfb_mma_col = 0;
        if constexpr (IsSfbUnaligned) {
            const uint32_t sfb_row_col =
                (sfb_row0(scheduler) % kSfbAtomRows) / kSfbWordRows;
            sfb_mma_col = sfb_row_col & ~1u;
        }
        auto thr_tSFB_s2t_tile = thr_tSFB_s2t;
        auto tmem_SFB_mma = [&]() {
            if constexpr (IsCtaN64) {
                auto tmem_SFB_tmp = tmem_SFB;
                tmem_SFB_tmp.data() =
                    tmem_SFB_tmp.data().get() + (n_idx % VSPerCtaN) * 2;
                return tmem_SFB_tmp;
            } else if constexpr (IsSfbUnaligned) {
                auto tmem_SFB_tmp = tmem_SFB;
                tmem_SFB_tmp.data() = tmem_SFB_tmp.data().get() + sfb_mma_col;
                return tmem_SFB_tmp;
            } else {
                return tmem_SFB;
            }
        }();

        tiled_mma.accumulate_ = cute::UMMA::ScaleOut::Zero;
        for (uint32_t k_tile_id = 0; k_tile_id < tile_num_k; ++k_tile_id) {
            prologue_stage_idx = mainloop_pipe_consumer_state.index();
            if (k_tile_id != 0 || !next_tile_ready) {
                mainloop_pipeline.consumer_wait(mainloop_pipe_consumer_state);
            }
            if (select_thr) {
                cute::copy(tiled_copy_s2t_SFA,
                           thr_sSFA_s2t(cute::_, cute::_, cute::_, cute::_,
                                        prologue_stage_idx),
                           thr_tSFA_s2t(cute::_, cute::_, cute::_, cute::_));
                cute::copy(
                    tiled_copy_s2t_SFB,
                    thr_sSFB_s2t(cute::_, cute::_, cute::_, cute::_,
                                 prologue_stage_idx),
                    thr_tSFB_s2t_tile(cute::_, cute::_, cute::_, cute::_));
            }

            CUTLASS_PRAGMA_UNROLL
            for (uint32_t k_block_id = 0; k_block_id < iter_k; ++k_block_id) {
                cute::gemm(
                    tiled_mma.with(tiled_mma.accumulate_,
                                   tmem_SFA(cute::_, cute::_, k_block_id),
                                   tmem_SFB_mma(cute::_, cute::_, k_block_id)),
                    tile_rA(cute::_, cute::_, k_block_id, prologue_stage_idx),
                    tile_rB(cute::_, cute::_, k_block_id, prologue_stage_idx),
                    tmem_accumulators(cute::_, cute::_, cute::_,
                                      epilogue_stage_idx));
                tiled_mma.accumulate_ = cute::UMMA::ScaleOut::One;
            }

            mainloop_pipeline.consumer_release(mainloop_pipe_consumer_state);

            ++mainloop_pipe_consumer_state;
        }

        accumulator_pipeline.producer_commit(accumulator_pipe_producer_state);

        ++accumulator_pipe_producer_state;
        scheduler.advance();
        next_tile_ready = scheduler.is_valid();
        if (next_tile_ready) {
            accumulator_pipeline.producer_acquire(
                accumulator_pipe_producer_state);
            mainloop_pipeline.consumer_wait(mainloop_pipe_consumer_state);
        }

        if constexpr (KernelTraits::KTmemOverlapCols > 0) {
            cutlass::arch::NamedBarrier overlap_barrier(kOverlapBarThreads, 0);
            overlap_barrier.arrive_and_wait();

            if constexpr (KernelTraits::KNumCTA > 1) {
                cutlass::arch::ClusterBarrier::wait(
                    &shared_storage.overlap_cluster_bar, overlap_phase);
                overlap_phase ^= 1;
            }
        }
    }

    accumulator_pipeline.producer_tail(accumulator_pipe_producer_state);
}

}  // namespace halops
