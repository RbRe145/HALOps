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
#include "common/sm100_arch.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_traits.cuh"
#include "kernel/gemm/tile_scheduler.cuh"

namespace halops {

template <typename KernelTraits>
struct CollectiveMainloop {
    using GmemTiledLoad =
        cute::conditional_t<KernelTraits::KNumCTA == 1, cute::SM90_TMA_LOAD,
                            cute::SM100_TMA_2SM_LOAD_MULTICAST>;

    using TiledMma = typename KernelTraits::TiledMma;
    using TiledMma_SF = typename KernelTraits::TiledMma_SF;
    using AtomThrID = typename TiledMma::AtomThrID;
    using UtccpOp = cute::conditional_t<KernelTraits::KNumCTA == 1,
                                        cute::SM100_UTCCP_4x32dp128bit_1cta,
                                        cute::SM100_UTCCP_4x32dp128bit_2cta>;

    using TileShape = typename KernelTraits::TileShape;
    using TileShape_SF = typename KernelTraits::TileShape_SF;
    using ClusterShape_MNK = typename KernelTraits::ClusterShape_MNK;
    using EpilogueTile = typename KernelTraits::EpilogueTile;
    using AtomThrShapeMNK =
        cute::Shape<decltype(cute::shape<0>(
                        typename TiledMma::ThrLayoutVMNK{})),
                    cute::_1, cute::_1>;

    using TypeA = typename KernelTraits::TypeA;
    using TypeB = typename KernelTraits::TypeB;
    using TypeSF = typename KernelTraits::TypeSF;

    using SmemLayoutAtomA = typename KernelTraits::SmemLayoutAtomA;
    using SmemLayoutAtomB = typename KernelTraits::SmemLayoutAtomB;
    using SmemLayoutA = typename KernelTraits::SmemLayoutA;
    using SmemLayoutB = typename KernelTraits::SmemLayoutB;
    using SmemLayoutAtomSFA = typename KernelTraits::SmemLayoutAtomSFA;
    using SmemLayoutAtomSFB = typename KernelTraits::SmemLayoutAtomSFB;
    using SmemLayoutSFA = typename KernelTraits::SmemLayoutSFA;
    using SmemLayoutSFB = typename KernelTraits::SmemLayoutSFB;

    using ShapeA = cute::Shape<int32_t, int32_t, int32_t>;
    using StrideA = cute::Shape<int32_t, cute::_1, int32_t>;
    using LayoutA = cute::Layout<ShapeA, StrideA>;

    using ShapeB = cute::Shape<int32_t, int32_t, int32_t>;
    using StrideB = cute::Shape<int32_t, cute::_1, int32_t>;
    using LayoutB = cute::Layout<ShapeB, StrideB>;

    using LayoutSFA = typename KernelTraits::LayoutSFA;
    using LayoutSFB = typename KernelTraits::LayoutSFB;

    using ClusterLayout_VMNK = decltype(cute::tiled_divide(
        cute::make_layout(ClusterShape_MNK{}),
        cute::make_tile(typename TiledMma::AtomThrID{})));

    static constexpr bool IsSfbUnaligned = KernelTraits::IsSfbUnaligned;
    static constexpr int KSfbAtoms = KernelTraits::KSfbAtoms;
    static constexpr int kSfbAtomBytes = 512;
    static constexpr int kSfbAtomRows = 128;
    static constexpr int kSfbWordRows = 32;
    static constexpr int kSfbLaneBytes = 16;
    static constexpr int kNarrowARowAlign = 8;
    static constexpr int kTileModes = 3;
    static constexpr int kOverlapEpilogueWarps = 4;
    static constexpr int kOverlapBarThreads =
        kOverlapEpilogueWarps * kWarp + kWarp;
    static constexpr bool IsSfbRowShift = KernelTraits::IsSfbRowShift;
    using GmemTiledLoadSfb =
        cute::conditional_t<KernelTraits::IsSfbUnaligned &&
                                KernelTraits::KNumCTA == 2,
                            cute::SM100_TMA_2SM_LOAD, GmemTiledLoad>;
    using ClusterShapeSfb =
        cute::conditional_t<KernelTraits::IsSfbUnaligned,
                            cute::Shape<cute::_1, cute::_1, cute::_1>,
                            ClusterShape_MNK>;
    using ClusterLayoutSfb_VMNK = decltype(cute::tiled_divide(
        cute::make_layout(ClusterShapeSfb{}),
        cute::make_tile(typename TiledMma_SF::AtomThrID{})));
    using TMALoad_A = decltype(cute::make_tma_atom_A_sm100(
        GmemTiledLoad{},
        cute::make_tensor(
            cute::make_gmem_ptr(
                static_cast<typename TiledMma::ValTypeA const*>(nullptr)),
            cute::repeat_like(StrideA{}, int32_t(0)), StrideA{}),
        SmemLayoutA{}(cute::_, cute::_, cute::_, cute::Int<0>{}), TileShape{},
        TiledMma{}, ClusterLayout_VMNK{}));
    using TMALoad_B = decltype(cute::make_tma_atom_B_sm100(
        GmemTiledLoad{},
        cute::make_tensor(
            cute::make_gmem_ptr(
                static_cast<typename TiledMma::ValTypeB const*>(nullptr)),
            cute::repeat_like(StrideB{}, int32_t(0)), StrideB{}),
        SmemLayoutB{}(cute::_, cute::_, cute::_, cute::Int<0>{}), TileShape{},
        TiledMma{}, ClusterLayout_VMNK{}));
    using TMALoad_SFA = decltype(cute::make_tma_atom_A_sm100<uint16_t>(
        GmemTiledLoad{},
        cute::make_tensor(static_cast<TypeSF const*>(nullptr), LayoutSFA{}),
        SmemLayoutSFA{}(cute::_, cute::_, cute::_, cute::Int<0>{}), TileShape{},
        TiledMma{}, ClusterLayout_VMNK{}));

    struct NoSfbTma {};
    static auto make_sfb_tma_atom() {
        if constexpr (IsSfbUnaligned) {
            return NoSfbTma{};
        } else {
            return cute::make_tma_atom_B_sm100<uint16_t>(
                GmemTiledLoadSfb{},
                cute::make_tensor(static_cast<TypeSF const*>(nullptr),
                                  LayoutSFB{}),
                SmemLayoutSFB{}(cute::_, cute::_, cute::_, cute::Int<0>{}),
                TileShape_SF{}, TiledMma_SF{}, ClusterLayoutSfb_VMNK{});
        }
    }
    using TMALoad_SFB = decltype(make_sfb_tma_atom());

    static constexpr bool SwapAB = KernelTraits::SwapAB;

    static constexpr bool IsCtaNSmall = KernelTraits::IsCtaNSmall;
    static constexpr int IsCtaN64 = KernelTraits::IsCtaN64;
    static constexpr int VSPerCtaN = IsCtaN64 ? 2 : 1;

    using SharedStorage = typename KernelTraits::SharedStorage;
    using MainloopPipeline = typename KernelTraits::MainloopPipeline;
    using MainloopPipelineState = typename KernelTraits::MainloopPipelineState;
    using AccumulatorPipeline = typename KernelTraits::AccumulatorPipeline;
    using AccumulatorPipelineState =
        typename KernelTraits::AccumulatorPipelineState;

    static constexpr uint32_t TmaTransactionBytesAFull =
        cutlass::bits_to_bytes(static_cast<uint32_t>(
            cute::cosize(cute::take<0, 3>(SmemLayoutA{})) *
            cute::sizeof_bits_v<TypeA> * cute::size(AtomThrShapeMNK{})));
    static constexpr uint32_t TmaTransactionBytesA = TmaTransactionBytesAFull;
    CUTLASS_HOST_DEVICE static int NarrowARows(int m, int num_experts);
    // Bytes the A/B/SF TMA actually delivers for this launch.
    CUTLASS_DEVICE static uint32_t TmaTransactionBytesABFor(int m,
                                                            int num_experts);
    static constexpr uint32_t TmaTransactionBytesB =
        cutlass::bits_to_bytes(static_cast<uint32_t>(
            cute::cosize(cute::take<0, 3>(SmemLayoutB{})) *
            cute::sizeof_bits_v<TypeB> * cute::size(AtomThrShapeMNK{})));
    static constexpr uint32_t TmaTransactionBytesSFA =
        cutlass::bits_to_bytes(static_cast<uint32_t>(
            cute::cosize(cute::take<0, 3>(SmemLayoutSFA{})) *
            cute::sizeof_bits_v<TypeSF> * cute::size(AtomThrShapeMNK{})));
    static constexpr uint32_t TmaTransactionBytesSfbStage =
        cutlass::bits_to_bytes(static_cast<uint32_t>(
            cute::cosize(cute::take<0, 3>(SmemLayoutSFB{})) *
            cute::sizeof_bits_v<TypeSF>));

    static constexpr uint32_t TmaTransactionBytesSFB =
        TmaTransactionBytesSfbStage * cute::size(AtomThrShapeMNK{});
    static constexpr uint32_t KSfbReadyTx = 16;
    static constexpr uint32_t TmaTransactionBytesAB =
        TmaTransactionBytesA + TmaTransactionBytesB + TmaTransactionBytesSFA +
        (IsSfbRowShift ? KSfbReadyTx * KernelTraits::KNumCTA
                       : TmaTransactionBytesSFB);

    struct Arguments {
        TypeA const* ptr_a;
        TypeB const* ptr_b;
        TypeSF const* ptr_sfa;
        TypeSF const* ptr_sfb;

        LayoutA layout_A;
        LayoutB layout_B;
        LayoutSFA layout_SFA;
        LayoutSFB layout_SFB;
        int k;
        int m;
        int num_experts = 1;
    };

    struct Params {
        LayoutA layout_A;
        LayoutB layout_B;
        LayoutSFA layout_SFA;
        LayoutSFB layout_SFB;
        TMALoad_A tma_load_A;
        TMALoad_B tma_load_B;
        TMALoad_SFA tma_load_SFA;
        TMALoad_SFB tma_load_SFB;
        cute::TmaDescriptor sfb_run_desc;
        cute::TmaDescriptor a_run_desc;
        cute::TmaDescriptor act_row_desc;
        int m;
        int k;
        int num_experts;
    };

    CUTLASS_DEVICE static auto init_tmem_tensors() {
        TiledMma tiled_mma;
        auto acc_shape =
            cute::partition_shape_C(TiledMma{}, cute::take<0, 2>(TileShape{}));

        static constexpr int OverlapCols = KernelTraits::KTmemOverlapCols;
        static constexpr bool UseCustomOverlap =
            (OverlapCols > 0 && KernelTraits::KEpilogueStages > 1);
        static constexpr bool IsOverlappingAccum = UseCustomOverlap;

        using OverlapTile = cute::conditional_t<
            UseCustomOverlap,
            cute::Shape<decltype(cute::size<0>(EpilogueTile{})),
                        cute::Int<OverlapCols>>,
            EpilogueTile>;

        cute::Tensor tmem_accumulators =
            cutlass::detail::make_sm100_accumulator<
                KernelTraits::KEpilogueStages, IsOverlappingAccum>(
                tiled_mma, acc_shape, OverlapTile{});

        cute::Tensor tmem_SFA =
            cute::make_tensor<typename TiledMma::FrgTypeSFA>(
                cute::shape(SmemLayoutAtomSFA{}));
        cute::Tensor tmem_SFB =
            cute::make_tensor<typename TiledMma::FrgTypeSFB>(
                cute::shape(SmemLayoutAtomSFB{}));

        TmemStorage<decltype(tmem_accumulators), decltype(tmem_SFA),
                    decltype(tmem_SFB)>
            tmem_storage;
        tmem_storage.tmem_accumulators = tmem_accumulators;
        tmem_storage.tmem_SFA = tmem_SFA;
        tmem_storage.tmem_SFB = tmem_SFB;
        return tmem_storage;
    }

    template <class TmemStorage>
    CUTLASS_DEVICE static void set_tmem_offsets(TmemStorage& tmem_storage,
                                                uint32_t tmem_base_addr);

    static Params to_underlying_arguments(Arguments const& args);

    CUTLASS_DEVICE void tma_loadAB(Params const& mainloop_params,
                                   MainloopPipeline& mainloop_pipeline,
                                   SharedStorage& shared_storage,
                                   TiledMma& tiled_mma,
                                   TileScheduler<KernelTraits>& scheduler) {
        tma_loadAB_impl(mainloop_params, mainloop_pipeline, mainloop_pipeline,
                        shared_storage, tiled_mma, scheduler);
    }

  private:
    template <typename ABPipeline>
    CUTLASS_DEVICE void tma_loadAB_impl(Params const& mainloop_params,
                                        ABPipeline& ab_pipeline, ABPipeline&,
                                        SharedStorage& shared_storage,
                                        TiledMma& tiled_mma,
                                        TileScheduler<KernelTraits>& scheduler);

  public:
    CUTLASS_DEVICE static uint32_t sfb_row0(
        TileScheduler<KernelTraits> const& scheduler) {
        if constexpr (KernelTraits::KActRowTma) {
            return scheduler.act_row0();
        } else {
            return scheduler.n_idx() * cute::size<1>(TileShape{});
        }
    }

    // Shift one SFB stage up by 32 rows (odd in-atom offset -> even): rotate
    // the atom's four 32-row words, the tail one coming from the next atom.
    CUTLASS_DEVICE static void sfb_shift_rows_stage(SharedStorage& storage,
                                                    uint32_t stage_idx);

    // Rewriter warps split the stages: wait each owned one on `sf_full`, then
    // shift it on an odd starting column and complete `KSfbReadyTx`.
    CUTLASS_DEVICE void sfb_shift_rows(Params const& mainloop_params,
                                       SharedStorage& shared_storage,
                                       TileScheduler<KernelTraits>& scheduler,
                                       uint32_t xpose);

    template <class TmemStorage>
    CUTLASS_DEVICE void mma(Params const& mainloop_params,
                            MainloopPipeline& mainloop_pipeline,
                            AccumulatorPipeline& accumulator_pipeline,
                            SharedStorage& shared_storage,
                            TmemStorage& tmem_storage, TiledMma& tiled_mma,
                            TileScheduler<KernelTraits>& scheduler);
};

}  // namespace halops
