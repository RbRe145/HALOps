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
template <typename ABPipeline>
CUTLASS_DEVICE void CollectiveMainloop<KernelTraits>::tma_loadAB_impl(
    Params const& mainloop_params, ABPipeline& ab_pipeline, ABPipeline&,
    SharedStorage& shared_storage, TiledMma& tiled_mma,
    TileScheduler<KernelTraits>& scheduler) {
    bool select_thr = cute::elect_one_sync();

    uint32_t tile_num_k =
        cute::ceil_div(mainloop_params.k, cute::size<2>(TileShape{}));

    int block_rank_in_cluster = cute::block_rank_in_cluster();

    cute::Layout cluster_layout_vmnk =
        cute::tiled_divide(cute::make_layout(ClusterShape_MNK{}),
                           cute::make_tile(typename TiledMma::AtomThrID{}));
    auto cta_coord_vmnk =
        cluster_layout_vmnk.get_flat_coord(block_rank_in_cluster);

    cute::Layout cluster_layout_sfb_vmnk =
        cute::tiled_divide(cute::make_layout(ClusterShapeSfb{}),
                           cute::make_tile(typename TiledMma_SF::AtomThrID{}));
    auto cta_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
        IsSfbUnaligned ? 0 : block_rank_in_cluster);

    const int narrow_rows =
        NarrowARows(mainloop_params.m, mainloop_params.num_experts);
    const bool narrow_a = KernelTraits::KNarrowA && narrow_rows > 0;
    uint16_t mcast_mask_a =
        cute::create_tma_multicast_mask<2>(cluster_layout_vmnk, cta_coord_vmnk);
    uint16_t mcast_mask_b =
        cute::create_tma_multicast_mask<1>(cluster_layout_vmnk, cta_coord_vmnk);
    uint16_t mcast_mask_sfa =
        cute::create_tma_multicast_mask<2>(cluster_layout_vmnk, cta_coord_vmnk);
    uint16_t mcast_mask_sfb = cute::create_tma_multicast_mask<1>(
        cluster_layout_sfb_vmnk, cta_coord_sfb_vmnk);

    cute::Tensor A = [&]() {
        if constexpr (SwapAB) {
            return mainloop_params.tma_load_A.get_tma_tensor(
                mainloop_params.layout_A.shape());
        } else {
            return mainloop_params.tma_load_A.get_tma_tensor(
                mainloop_params.layout_A.shape())(cute::_, cute::_,
                                                  cute::Int<0>{});
        }
    }();
    cute::Tensor B = [&]() {
        if constexpr (SwapAB) {
            return mainloop_params.tma_load_B.get_tma_tensor(
                mainloop_params.layout_B.shape())(cute::_, cute::_,
                                                  cute::Int<0>{});
        } else {
            return mainloop_params.tma_load_B.get_tma_tensor(
                mainloop_params.layout_B.shape());
        }
    }();
    cute::Tensor cta_sA = shared_storage.tensor_sA();
    cute::Tensor cta_sB = shared_storage.tensor_sB();
    cute::ThrMMA cta_mma = tiled_mma.get_slice(block_rank_in_cluster);

    cute::Tensor gA = cute::local_tile(
        A, TileShape{}, cute::make_coord(cute::_, cute::_, cute::_),
        cute::Step<cute::_1, cute::X, cute::_1>{});
    cute::Tensor gB = cute::local_tile(
        B, TileShape{}, cute::make_coord(cute::_, cute::_, cute::_),
        cute::Step<cute::X, cute::_1, cute::_1>{});

    cute::Tensor cta_gA = cta_mma.partition_A(gA);
    cute::Tensor cta_gB = cta_mma.partition_B(gB);

    auto [tma_gA, tma_sA] = cute::tma_partition(
        mainloop_params.tma_load_A, cute::get<2>(cta_coord_vmnk),
        cute::make_layout(cute::size<2>(cluster_layout_vmnk)),
        cute::group_modes<0, kTileModes>(cta_sA),
        cute::group_modes<0, kTileModes>(cta_gA));
    auto [tma_gB, tma_sB] = cute::tma_partition(
        mainloop_params.tma_load_B, cute::get<1>(cta_coord_vmnk),
        cute::make_layout(cute::size<1>(cluster_layout_vmnk)),
        cute::group_modes<0, kTileModes>(cta_sB),
        cute::group_modes<0, kTileModes>(cta_gB));

    cute::Tensor SFA = [&]() {
        if constexpr (SwapAB) {
            return mainloop_params.tma_load_SFA.get_tma_tensor(
                mainloop_params.layout_SFA.shape());
        } else {
            return mainloop_params.tma_load_SFA.get_tma_tensor(
                mainloop_params.layout_SFA.shape())(cute::_, cute::_,
                                                    cute::Int<0>{});
        }
    }();
    auto SFB = [&]() {
        if constexpr (IsSfbUnaligned) {
            return 0;
        } else if constexpr (SwapAB) {
            if constexpr (IsCtaN64) {
                cute::Tensor mSFB_tmp =
                    mainloop_params.tma_load_SFB.get_tma_tensor(
                        mainloop_params.layout_SFB.shape())(cute::_, cute::_,
                                                            cute::Int<0>{});
                auto new_shape = cute::make_shape(
                    cute::make_shape(
                        cute::shape<0, 0>(mSFB_tmp),
                        cute::make_shape(cute::Int<VSPerCtaN>{},
                                         cute::shape<0, 1>(mSFB_tmp))),
                    cute::shape<1>(mSFB_tmp));
                auto new_stride = cute::make_stride(
                    cute::make_stride(
                        cute::stride<0, 0>(mSFB_tmp),
                        cute::make_stride(cute::_0{},
                                          cute::stride<0, 1>(mSFB_tmp))),
                    cute::stride<1>(mSFB_tmp));
                return cute::make_tensor(
                    mSFB_tmp.data(), cute::make_layout(new_shape, new_stride));
            } else {
                return mainloop_params.tma_load_SFB.get_tma_tensor(
                    mainloop_params.layout_SFB.shape())(cute::_, cute::_,
                                                        cute::Int<0>{});
            }
        } else {
            if constexpr (IsCtaN64) {
                cute::Tensor mSFB_tmp =
                    mainloop_params.tma_load_SFB.get_tma_tensor(
                        mainloop_params.layout_SFB.shape());
                auto new_shape = cute::make_shape(
                    cute::make_shape(
                        cute::shape<0, 0>(mSFB_tmp),
                        cute::make_shape(cute::Int<VSPerCtaN>{},
                                         cute::shape<0, 1>(mSFB_tmp))),
                    cute::shape<1>(mSFB_tmp), cute::shape<2>(mSFB_tmp));
                auto new_stride = cute::make_stride(
                    cute::make_stride(
                        cute::stride<0, 0>(mSFB_tmp),
                        cute::make_stride(cute::_0{},
                                          cute::stride<0, 1>(mSFB_tmp))),
                    cute::stride<1>(mSFB_tmp), cute::stride<2>(mSFB_tmp));
                return cute::make_tensor(
                    mSFB_tmp.data(), cute::make_layout(new_shape, new_stride));
            } else {
                return mainloop_params.tma_load_SFB.get_tma_tensor(
                    mainloop_params.layout_SFB.shape());
            }
        }
    }();
    cute::Tensor cta_sSFA = shared_storage.tensor_sSFA();
    cute::Tensor cta_sSFB = shared_storage.tensor_sSFB();
    cute::ThrMMA cta_mma_sfb = TiledMma_SF{}.get_slice(
        block_rank_in_cluster % cute::size(typename TiledMma_SF::AtomThrID{}));

    cute::Tensor gSFA = cute::local_tile(
        SFA, TileShape{}, cute::make_coord(cute::_, cute::_, cute::_),
        cute::Step<cute::_1, cute::X, cute::_1>{});
    cute::Tensor cta_gSFA = cta_mma.partition_A(gSFA);

    auto [tma_gSFA, tma_sSFA] = cute::tma_partition(
        mainloop_params.tma_load_SFA, cute::get<2>(cta_coord_vmnk),
        cute::make_layout(cute::size<2>(cluster_layout_vmnk)),
        cute::group_modes<0, kTileModes>(cta_sSFA),
        cute::group_modes<0, kTileModes>(cta_gSFA));
    auto [tma_gSFB, tma_sSFB] = [&]() {
        if constexpr (IsSfbUnaligned) {
            return cute::make_tuple(0, 0);
        } else {
            cute::Tensor gSFB =
                cute::local_tile(SFB, TileShape_SF{},
                                 cute::make_coord(cute::_, cute::_, cute::_),
                                 cute::Step<cute::X, cute::_1, cute::_1>{});
            cute::Tensor cta_gSFB = cta_mma_sfb.partition_B(gSFB);
            return cute::tma_partition(
                mainloop_params.tma_load_SFB, cute::get<1>(cta_coord_sfb_vmnk),
                cute::make_layout(cute::size<1>(cluster_layout_sfb_vmnk)),
                cute::group_modes<0, kTileModes>(cta_sSFB),
                cute::group_modes<0, kTileModes>(cta_gSFB));
        }
    }();

    using BarrierType = typename ABPipeline::ProducerBarrierType;

    using ActivePipeline = ABPipeline;
    using ActiveState = typename ABPipeline::PipelineState;
    ActiveState mainloop_pipe_producer_state =
        cutlass::make_producer_start_state<ABPipeline>();

    uint32_t prologue_stage_idx = 0;

    [[maybe_unused]] constexpr int kSfbStageElems =
        IsSfbUnaligned ? cute::size(cute::filter_zeros(SmemLayoutAtomSFB{}))
                       : 0;
    [[maybe_unused]] auto issue_sfb_run = [&](uint64_t* bar, uint32_t stage,
                                              uint32_t k_tile_id,
                                              uint32_t b_row0,
                                              uint32_t expert_idx) {
        using SfbLoad3D =
            cute::conditional_t<IsSfbRowShift || KernelTraits::KNumCTA == 1,
                                cute::SM90_TMA_LOAD_3D,
                                cute::SM100_TMA_2SM_LOAD_3D>;
        const int32_t expert_atoms =
            SwapAB ? 0
                   : static_cast<int32_t>(
                         expert_idx *
                         cute::ceil_div(cute::size<0>(mainloop_params.layout_B),
                                        static_cast<int>(kSfbAtomRows)));
        SfbLoad3D::copy(
            &mainloop_params.sfb_run_desc, bar,
            static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
            shared_storage.SFB.begin() + stage * kSfbStageElems, 0,
            static_cast<int32_t>(k_tile_id),
            expert_atoms + static_cast<int32_t>(b_row0 / kSfbAtomRows));
    };

    const auto a_tile = [](auto& t, uint32_t m, uint32_t k, uint32_t e) {
        if constexpr (SwapAB) {
            return t(cute::_, m, k, e);
        } else {
            return t(cute::_, m, k);
        }
    };
    const auto b_tile = [](auto& t, uint32_t n, uint32_t k, uint32_t e) {
        if constexpr (SwapAB) {
            return t(cute::_, n, k);
        } else {
            return t(cute::_, n, k, e);
        }
    };
    [[maybe_unused]] constexpr int kBStageRows =
        cute::cosize(cute::take<0, kTileModes>(SmemLayoutB{})) /
        KernelTraits::KBlockK;
    [[maybe_unused]] const auto load_rows =
        [&](const cute::TmaDescriptor* desc, BarrierType* bar, auto* smem_base,
            int smem_row, uint32_t k, int32_t row) {
            using RowLoad = cute::conditional_t<KernelTraits::KNumCTA == 1,
                                                cute::SM90_TMA_LOAD_2D,
                                                cute::SM100_TMA_2SM_LOAD_2D>;
            RowLoad::copy(
                desc, reinterpret_cast<uint64_t*>(bar),
                static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                smem_base + smem_row * KernelTraits::KBlockK,
                static_cast<int32_t>(k * KernelTraits::KBlockK), row);
        };

    while (scheduler.is_valid()) {
        uint32_t m_idx = scheduler.m_idx();
        uint32_t n_idx = scheduler.n_idx();
        uint32_t expert_idx = scheduler.expert_idx();
        const uint32_t b_row0 = sfb_row0(scheduler);
        int32_t narrow_row = 0;
        int32_t narrow_smem_row = 0;
        if constexpr (KernelTraits::KNarrowA) {
            const int32_t lo =
                static_cast<int32_t>(m_idx) * KernelTraits::KBlockM;
            narrow_row = cute::min(
                cute::max(static_cast<int32_t>(expert_idx) * narrow_rows, lo),
                lo + KernelTraits::KBlockM - narrow_rows);
            narrow_smem_row = narrow_row - lo;
        }
        for (uint32_t k_tile_id = 0; k_tile_id < tile_num_k; ++k_tile_id) {
            ab_pipeline.producer_acquire(mainloop_pipe_producer_state);
            BarrierType* tma_barrier =
                ab_pipeline.producer_get_barrier(mainloop_pipe_producer_state);
            prologue_stage_idx = mainloop_pipe_producer_state.index();

            if (select_thr) {
                if constexpr (IsSfbRowShift) {
                    cutlass::arch::ClusterTransactionBarrier::
                        arrive_and_expect_tx(
                            &shared_storage.sf_full[prologue_stage_idx],
                            TmaTransactionBytesSfbStage);
                    issue_sfb_run(
                        reinterpret_cast<uint64_t*>(
                            &shared_storage.sf_full[prologue_stage_idx]),
                        prologue_stage_idx, k_tile_id, b_row0, expert_idx);
                }
                bool a_issued = false;
                if constexpr (KernelTraits::KNarrowA) {
                    if (narrow_a) {
                        load_rows(&mainloop_params.a_run_desc, tma_barrier,
                                  shared_storage.A.begin(),
                                  prologue_stage_idx * KernelTraits::KBlockM +
                                      narrow_smem_row,
                                  k_tile_id, narrow_row);
                        a_issued = true;
                    }
                }
                if (!a_issued) {
                    cute::copy(
                        mainloop_params.tma_load_A.with(*tma_barrier,
                                                        mcast_mask_a),
                        a_tile(tma_gA, m_idx, k_tile_id, expert_idx),
                        tma_sA(cute::_, (cute::Int<0>{}, prologue_stage_idx)));
                }
                if constexpr (KernelTraits::KActRowTma) {
                    load_rows(
                        &mainloop_params.act_row_desc, tma_barrier,
                        shared_storage.B.begin(),
                        prologue_stage_idx * kBStageRows, k_tile_id,
                        b_row0 + scheduler.cta_v() * (KernelTraits::KBlockN /
                                                      KernelTraits::KNumCTA));
                } else {
                    cute::copy(
                        mainloop_params.tma_load_B.with(*tma_barrier,
                                                        mcast_mask_b),
                        b_tile(tma_gB, n_idx, k_tile_id, expert_idx),
                        tma_sB(cute::_, (cute::Int<0>{}, prologue_stage_idx)));
                }
                cute::copy(
                    mainloop_params.tma_load_SFA.with(*tma_barrier,
                                                      mcast_mask_sfa),
                    a_tile(tma_gSFA, m_idx, k_tile_id, expert_idx),
                    tma_sSFA(cute::_, (cute::Int<0>{}, prologue_stage_idx)));
                if constexpr (!IsSfbUnaligned) {
                    cute::copy(mainloop_params.tma_load_SFB.with(
                                   *tma_barrier, mcast_mask_sfb),
                               b_tile(tma_gSFB, n_idx, k_tile_id, expert_idx),
                               tma_sSFB(cute::_,
                                        (cute::Int<0>{}, prologue_stage_idx)));
                } else if constexpr (!IsSfbRowShift) {
                    issue_sfb_run(tma_barrier, prologue_stage_idx, k_tile_id,
                                  b_row0, expert_idx);
                }
            }
            ++mainloop_pipe_producer_state;
        }
        scheduler.advance();
    }
    ab_pipeline.producer_tail(mainloop_pipe_producer_state);
}

template <typename KernelTraits>
CUTLASS_DEVICE void CollectiveMainloop<KernelTraits>::sfb_shift_rows_stage(
    SharedStorage& storage, uint32_t stage_idx) {
    const int lane = cutlass::canonical_lane_idx();
    char* base = reinterpret_cast<char*>(storage.SFB.begin()) +
                 stage_idx * (KSfbAtoms * kSfbAtomBytes);
    uint4 v[KSfbAtoms];
    CUTLASS_PRAGMA_UNROLL
    for (int atom = 0; atom < KSfbAtoms; ++atom) {
        v[atom] = *reinterpret_cast<uint4 const*>(base + atom * kSfbAtomBytes +
                                                  lane * kSfbLaneBytes);
    }
    __syncwarp();
    CUTLASS_PRAGMA_UNROLL
    for (int atom = 0; atom < KSfbAtoms; ++atom) {
        uint4 w;
        w.x = v[atom].y;
        w.y = v[atom].z;
        w.z = v[atom].w;
        w.w = (atom + 1 < KSfbAtoms) ? v[atom + 1].x : 0u;
        *reinterpret_cast<uint4*>(base + atom * kSfbAtomBytes +
                                  lane * kSfbLaneBytes) = w;
    }
}

template <typename KernelTraits>
CUTLASS_DEVICE void CollectiveMainloop<KernelTraits>::sfb_shift_rows(
    Params const& mainloop_params, SharedStorage& shared_storage,
    TileScheduler<KernelTraits>& scheduler, uint32_t xpose) {
    static_assert(IsSfbRowShift,
                  "only the 224-column tiles rewrite their SFB stage");
    constexpr uint32_t kWarps = KernelTraits::KSfbTransposeWarps;
    const uint32_t tile_num_k =
        cute::ceil_div(mainloop_params.k, cute::size<2>(TileShape{}));
    const uint32_t leader_rank =
        cute::block_rank_in_cluster() - scheduler.cta_v();
    MainloopPipelineState stage;
    for (auto walk = scheduler; walk.is_valid(); walk.advance()) {
        const bool odd = ((sfb_row0(walk) % kSfbAtomRows) / kSfbWordRows) & 1;
        for (uint32_t k_tile_id = 0; k_tile_id < tile_num_k; ++k_tile_id) {
            const uint32_t s = stage.index();
            if (s % kWarps == xpose) {
                cutlass::arch::ClusterTransactionBarrier::wait(
                    &shared_storage.sf_full[s], stage.phase());
                if (odd) {
                    sfb_shift_rows_stage(shared_storage, s);
                    __syncwarp();
                    cutlass::arch::fence_view_async_shared();
                }
                if (cute::elect_one_sync()) {
                    cutlass::arch::ClusterTransactionBarrier::
                        complete_transaction(
                            reinterpret_cast<uint64_t const*>(
                                &shared_storage.mainloop.full_barrier_[s]),
                            leader_rank, KSfbReadyTx);
                }
                __syncwarp();
            }
            ++stage;
        }
    }
}

}  // namespace halops
