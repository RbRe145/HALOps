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

#include "common/pdl.cuh"
#include "common/sm100_arch.cuh"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/reg_reconfig.h"
#include "kernel/gemm/epilogue.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/mainloop_fwd.cuh"
#include "kernel/gemm/tile_scheduler.cuh"

namespace halops {

template <typename KernelTraits, typename MainloopParams,
          typename EpilogueParams, typename SchedulerParams>
__global__ void __launch_bounds__(KernelTraits::KThreads, 1)
    gemm_kernel(CUTE_GRID_CONSTANT const MainloopParams mainloop_params,
                CUTE_GRID_CONSTANT const EpilogueParams epilogue_params,
                CUTE_GRID_CONSTANT const SchedulerParams scheduler_params) {
    using ClusterShape = typename KernelTraits::ClusterShape_MNK;
    using TiledMma = typename KernelTraits::TiledMma;
    using SharedStorage = typename KernelTraits::SharedStorage;
    using CollectiveMainloop = CollectiveMainloop<KernelTraits>;
    using CollectiveEpilogue = CollectiveEpilogue<KernelTraits>;

    using MainloopPipeline = typename CollectiveMainloop::MainloopPipeline;
    using MainloopPipelineState =
        typename CollectiveMainloop::MainloopPipelineState;
    using AccumulatorPipeline =
        typename CollectiveEpilogue::AccumulatorPipeline;
    using AccumulatorPipelineState =
        typename CollectiveEpilogue::AccumulatorPipelineState;
    using BiasPipeline = typename KernelTraits::BiasPipeline;
    using BiasPipelineState = typename KernelTraits::BiasPipelineState;
    using AtomThrShapeMNK = typename CollectiveMainloop::AtomThrShapeMNK;
    static constexpr int KNumCTA = KernelTraits::KNumCTA;
    static constexpr int KClusterM = KernelTraits::KClusterM;
    static constexpr int KClusterN = KernelTraits::KClusterN;
    static constexpr int KClusterNum = KClusterM * KClusterN;
    static constexpr int KEpilogueWarpGroupCount =
        KernelTraits::KEpilogueWarpGroupCount;
    using TmemAllocator =
        cute::conditional_t<KNumCTA == 1, cute::TMEM::Allocator1Sm,
                            cute::TMEM::Allocator2Sm>;
    using X = cute::Underscore;

    auto tx = threadIdx.x;
    auto warp_idx = cutlass::canonical_warp_idx_sync();
    uint32_t lane_predicate = cute::elect_one_sync();
    auto tx_in_warp = tx % kWarp;

    auto cluster_shape = cutlass::detail::select_cluster_shape(ClusterShape{});
    dim3 block_id_in_cluster = cute::block_id_in_cluster();
    uint32_t cta_rank_in_cluster = cute::block_rank_in_cluster();
    int cta_coord_v =
        cta_rank_in_cluster % cute::size<0>(typename TiledMma::AtomThrID{});
    bool is_mma_leader_cta = cta_coord_v == 0;

    using Scheduler = TileScheduler<KernelTraits>;

    TiledMma tiled_mma{};
    CollectiveMainloop main_loop;
    CollectiveEpilogue epilogue_loop;
    extern __shared__ char shared_memory[];
    auto& shared_storage = *reinterpret_cast<SharedStorage*>(shared_memory);

    Scheduler scheduler(scheduler_params);

    bool is_load_ab_warp = (warp_idx == KernelTraits::KLoadABWarpId);

    if (is_load_ab_warp && lane_predicate) {
        cute::prefetch_tma_descriptor(
            mainloop_params.tma_load_A.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            mainloop_params.tma_load_B.get_tma_descriptor());
        cute::prefetch_tma_descriptor(
            mainloop_params.tma_load_SFA.get_tma_descriptor());
        if constexpr (KernelTraits::IsSfbUnaligned) {
            cute::prefetch_tma_descriptor(&mainloop_params.sfb_run_desc);
            if constexpr (KernelTraits::KActRowTma) {
                cute::prefetch_tma_descriptor(&mainloop_params.act_row_desc);
            }
        } else {
            cute::prefetch_tma_descriptor(
                mainloop_params.tma_load_SFB.get_tma_descriptor());
        }
    }
    if constexpr (KernelTraits::AddBias) {
        if (warp_idx == KernelTraits::KLoadCWarpId && lane_predicate) {
            cute::prefetch_tma_descriptor(
                epilogue_params.tma_load_c.get_tma_descriptor());
        }
    }

    if constexpr (KNumCTA > 1 && KernelTraits::KTmemOverlapCols > 0) {
        if (warp_idx == KernelTraits::KMmaWarpId && is_mma_leader_cta &&
            lane_predicate) {
            cutlass::arch::ClusterBarrier::init(
                &shared_storage.overlap_cluster_bar, KNumCTA - 1);
        }
        cutlass::arch::fence_barrier_init();
    }

    typename MainloopPipeline::Params mainloop_pipeline_params;
    if (is_load_ab_warp) {
        mainloop_pipeline_params.role =
            MainloopPipeline::ThreadCategory::Producer;
    }
    if (warp_idx == KernelTraits::KMmaWarpId) {
        mainloop_pipeline_params.role =
            MainloopPipeline::ThreadCategory::Consumer;
    }
    mainloop_pipeline_params.is_leader =
        tx_in_warp == 0 && is_mma_leader_cta && is_load_ab_warp;
    mainloop_pipeline_params.transaction_bytes =
        CollectiveMainloop::TmaTransactionBytesABFor(
            mainloop_params.m, mainloop_params.num_experts);

    mainloop_pipeline_params.initializing_warp = KernelTraits::KLoadABWarpId;

    if constexpr (KernelTraits::IsSfbRowShift) {
        if (warp_idx == KernelTraits::KSfbTransposeWarpId && lane_predicate) {
            CUTLASS_PRAGMA_UNROLL
            for (int s = 0; s < KernelTraits::KPrologueStages; ++s) {
                cutlass::arch::ClusterTransactionBarrier::init(
                    &shared_storage.sf_full[s], 1);
            }
        }
    }
    MainloopPipeline mainloop_pipeline(shared_storage.mainloop,
                                       mainloop_pipeline_params, cluster_shape,
                                       cute::true_type{}, cute::false_type{});
    mainloop_pipeline.init_masks(cluster_shape, block_id_in_cluster);

    typename AccumulatorPipeline::Params accumulator_pipeline_params;
    if (warp_idx == KernelTraits::KMmaWarpId) {
        accumulator_pipeline_params.role =
            AccumulatorPipeline::ThreadCategory::Producer;
    }
    if (warp_idx <= KernelTraits::KEpilogueWarpEndId) {
        accumulator_pipeline_params.role =
            AccumulatorPipeline::ThreadCategory::Consumer;
    }
    static constexpr int NumEpilogueWarps = KernelTraits::KEpilogueWarpEndId -
                                            KernelTraits::KEpilogueWarpStartId +
                                            1;
    accumulator_pipeline_params.producer_arv_count = 1;
    accumulator_pipeline_params.consumer_arv_count =
        cute::size(AtomThrShapeMNK{}) * NumEpilogueWarps * kWarp;
    accumulator_pipeline_params.initializing_warp = KernelTraits::KMmaWarpId;
    AccumulatorPipeline accumulator_pipeline(
        shared_storage.accumulator, accumulator_pipeline_params, cluster_shape,
        cute::true_type{}, cute::false_type{});
    accumulator_pipeline.init_masks(cluster_shape, block_id_in_cluster);

    typename BiasPipeline::Params bias_pipeline_params;
    if constexpr (KernelTraits::AddBias) {
        if (warp_idx == KernelTraits::KLoadCWarpId) {
            bias_pipeline_params.role = BiasPipeline::ThreadCategory::Producer;
        }
        if (warp_idx <= KernelTraits::KEpilogueWarpEndId) {
            bias_pipeline_params.role = BiasPipeline::ThreadCategory::Consumer;
        }
        bias_pipeline_params.producer_arv_count = 1;
        bias_pipeline_params.consumer_arv_count = NumEpilogueWarps * kWarp;
        bias_pipeline_params.transaction_bytes =
            CollectiveEpilogue::TmaTransactionBytesC;
        bias_pipeline_params.initializing_warp = KernelTraits::KLoadCWarpId;
    }
    BiasPipeline bias_pipeline(shared_storage.bias_pipeline,
                               bias_pipeline_params);

    TmemAllocator tmem_allocator{};
    if (warp_idx == KernelTraits::KMmaWarpId) {
        tmem_allocator.allocate(TmemAllocator::Sm100TmemCapacityColumns,
                                &shared_storage.tmem_base_ptr);
    }

    if constexpr (KernelTraits::KUsePdl) {
        pdl_wait();
    }

    if constexpr (KernelTraits::HasAlpha) {
        int ne = epilogue_params.num_experts;
        if (ne > KernelTraits::KMaxAlphaExperts)
            ne = KernelTraits::KMaxAlphaExperts;
        for (int i = threadIdx.x; i < ne; i += blockDim.x) {
            shared_storage.alpha[i] = epilogue_params.ptr_alpha[i];
        }
    }

    if constexpr (KClusterNum > 1) {
        cute::cluster_sync();
    } else {
        __syncthreads();
    }
    TmemStorage tmem_storage = main_loop.init_tmem_tensors();

    main_loop.set_tmem_offsets(tmem_storage, shared_storage.tmem_base_ptr);

    if (is_load_ab_warp) {
        if constexpr (KEpilogueWarpGroupCount != 1) {
            cutlass::arch::warpgroup_reg_dealloc<KernelTraits::KNumRegsOther>();
        }
        main_loop.tma_loadAB(mainloop_params, mainloop_pipeline, shared_storage,
                             tiled_mma, scheduler);
        if constexpr (KernelTraits::KUsePdl) {
            pdl_trigger();
        }
    } else if (warp_idx == KernelTraits::KMmaWarpId && is_mma_leader_cta) {
        if constexpr (KEpilogueWarpGroupCount != 1) {
            cutlass::arch::warpgroup_reg_dealloc<KernelTraits::KNumRegsOther>();
        }
        main_loop.mma(mainloop_params, mainloop_pipeline, accumulator_pipeline,
                      shared_storage, tmem_storage, tiled_mma, scheduler);
    } else if (KernelTraits::IsSfbRowShift &&
               warp_idx >= KernelTraits::KSfbTransposeWarpId) {
        if constexpr (KEpilogueWarpGroupCount != 1) {
            cutlass::arch::warpgroup_reg_dealloc<KernelTraits::KNumRegsOther>();
        }
        if constexpr (KernelTraits::IsSfbRowShift) {
            main_loop.sfb_shift_rows(
                mainloop_params, shared_storage, scheduler,
                warp_idx - KernelTraits::KSfbTransposeWarpId);
        }
    } else if (warp_idx <= KernelTraits::KEpilogueWarpEndId) {
        if constexpr (KEpilogueWarpGroupCount != 1) {
            cutlass::arch::warpgroup_reg_alloc<
                KernelTraits::KNumRegsEpilogue>();
        }
        epilogue_loop.epilogue(epilogue_params, accumulator_pipeline,
                               bias_pipeline, shared_storage, tmem_storage,
                               warp_idx, scheduler);
    } else if (KernelTraits::AddBias &&
               warp_idx == KernelTraits::KLoadCWarpId) {
        if constexpr (KEpilogueWarpGroupCount != 1) {
            cutlass::arch::warpgroup_reg_dealloc<KernelTraits::KNumRegsOther>();
        }
        epilogue_loop.load_c(epilogue_params, bias_pipeline, shared_storage,
                             scheduler);
    } else {
        if constexpr (KEpilogueWarpGroupCount != 1) {
            cutlass::arch::warpgroup_reg_dealloc<KernelTraits::KNumRegsOther>();
        }
    }

    if constexpr (KClusterNum > 1) {
        cute::cluster_arrive_relaxed();
        cute::cluster_wait();
    } else {
        __syncthreads();
    }

    if (warp_idx == KernelTraits::KMmaWarpId) {
        tmem_allocator.release_allocation_lock();
        tmem_allocator.free(shared_storage.tmem_base_ptr,
                            TmemAllocator::Sm100TmemCapacityColumns);
    }
}

}  // namespace halops
