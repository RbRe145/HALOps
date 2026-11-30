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

#include "common/activation.cuh"
#include "common/mx_quant.cuh"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/numeric_conversion.h"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel_traits.cuh"
#include "kernel/gemm/tile_scheduler.cuh"

namespace halops {

template <typename KernelTraits>
class CollectiveEpilogue {
  public:
    using TypeAccumulate = typename KernelTraits::TypeAccumulate;
    using TypeC = typename KernelTraits::TypeC;
    using TypeD = typename KernelTraits::TypeD;
    using TiledMma = typename KernelTraits::TiledMma;
    using TileShape = typename KernelTraits::TileShape;
    using EpilogueTile = typename KernelTraits::EpilogueTile;
    using EpiComputeTile = typename KernelTraits::EpiComputeTile;
    using ClusterShape_MNK = typename KernelTraits::ClusterShape_MNK;
    using CtaShape_MNK = typename KernelTraits::CtaShape_MNK;
    static constexpr int KNumCTA = KernelTraits::KNumCTA;
    static constexpr bool AddBias = KernelTraits::AddBias;
    static constexpr bool SwapAB = KernelTraits::SwapAB;
    static constexpr bool HasAlpha = KernelTraits::HasAlpha;
    static_assert(cute::rank(EpilogueTile{}) == 2,
                  "EpilogueTile must be rank-2: [EPI_TILE_M, EPI_TILE_N]");

    // Bias C is (num_experts, n) row-major in GMEM; TMA sees it as
    // (M_virtual, N, num_experts) with M-stride 0 (row broadcast).
    using ShapeC = cute::Shape<int32_t, int32_t, int32_t>;
    using StrideC = cute::Shape<cute::_0, cute::_1, int32_t>;
    using LayoutC = cute::Layout<ShapeC, StrideC>;

    using CopyOpT2R = typename KernelTraits::CopyOpT2R;
    using CopyOpT2R_Sub = typename KernelTraits::CopyOpT2R_Sub;
    using OverlapComputeTile = typename KernelTraits::OverlapComputeTile;
    // Bias uses plain TMA (no 2SM multicast); each CTA loads its own copy.
    using CopyOpG2S_Bias = cute::SM90_TMA_LOAD;
    using CopyOpS2R =
        decltype(cutlass::epilogue::collective::detail::sm100_get_smem_load_op<
                 StrideC, TypeC, TypeAccumulate, CopyOpT2R>());
    using SmemLayoutStageC = typename KernelTraits::SmemLayoutStageC;

    using SharedStorage = typename KernelTraits::SharedStorage;

    // make_tma_atom, not make_tma_copy: tma_partition needs a Copy_Atom.
    using TMALoad_C = decltype(cute::make_tma_atom(
        CopyOpG2S_Bias{},
        cute::make_tensor(
            cute::make_gmem_ptr(static_cast<TypeC const*>(nullptr)), ShapeC{},
            cute::append<3>(StrideC{}, cute::_0{})),
        SmemLayoutStageC{}, EpilogueTile{}, cute::_1{}));

    using AccumulatorPipeline = typename KernelTraits::AccumulatorPipeline;
    using AccumulatorPipelineState =
        typename KernelTraits::AccumulatorPipelineState;
    using BiasPipeline = typename KernelTraits::BiasPipeline;
    using BiasPipelineState = typename KernelTraits::BiasPipelineState;

    static constexpr uint32_t TmaTransactionBytesC =
        static_cast<uint32_t>(cute::cosize_v<SmemLayoutStageC> * sizeof(TypeC));

    static constexpr int KBiasStages = KernelTraits::KBiasStages;
    static constexpr uint16_t KMcastMaskC = 0;
    static constexpr int KGateRound = 2;
    static constexpr int KGluInterleave = 16;
    static constexpr int KHalfBits = 16;
    static constexpr int KTmemLaneShift = 16;
    static constexpr int KQuadRegs = 4;
    static constexpr int KBitsPerByte = 8;
    static constexpr int KFp8PerWord = 4;
    static constexpr int KAccReleaseAhead = 3;
    static constexpr int KSfGroupsPerWord = 4;
    static constexpr uint32_t KLowHalfMask = 0xffffu;
    static constexpr uint32_t KReplicateHalf = 0x10001u;

    struct Arguments {
        TypeC const* ptr_c;
        TypeD* ptr_d;
        int m;
        int n;
        int num_experts;
        float const* ptr_alpha = nullptr;
        uint8_t* ptr_sfd = nullptr;
        TypeC const* ptr_gate = nullptr;
        int rows_per_batch = 0;
        SituCoef situ{};
        int64_t gate_ld = 0;
    };

    struct Params {
        TMALoad_C tma_load_c;
        int m;
        int n;
        int num_experts;
        TypeD* ptr_d;
        float const* ptr_alpha = nullptr;
        uint8_t* ptr_sfd = nullptr;
        TypeC const* ptr_gate = nullptr;
        cute::TmaDescriptor d_desc;
        SituCoef situ;
        TypeC const* ptr_c = nullptr;
        int64_t d_ld;
        int64_t gate_ld;
    };

    static Params to_underlying_arguments(Arguments const& args);

    // Producer warp: TMA-loads one bias C stage per scheduled tile.
    CUTLASS_DEVICE void load_c(Params const& epilogue_params,
                               BiasPipeline& bias_pipeline,
                               SharedStorage& shared_storage,
                               TileScheduler<KernelTraits>& scheduler);

    static constexpr int KTileRows = cute::size < SwapAB ? 1
                                                         : 0 > (CtaShape_MNK{});

    // Rows [lo, hi) of D the current tile may store: all of D, or for Batch
    // the rows of the tile's batch (a tile straddling two batches runs once
    // per batch).  full: the whole CTA tile lies inside them.
    struct TileRows {
        size_t lo, hi;
        size_t row0;
        bool full;
    };
    CUTLASS_DEVICE static TileRows tile_rows(
        TileScheduler<KernelTraits> const& scheduler, size_t out_m,
        uint32_t block_m_idx, uint32_t n_idx) {
        size_t lo = 0, hi = out_m;
        if constexpr (KernelTraits::KernelType == KernelMode::Batch) {
            lo = (size_t)scheduler.expert_idx() * scheduler.max_m_per_expert();
            hi = lo + scheduler.max_m_per_expert();
        }
        size_t row0 = (size_t)(SwapAB ? n_idx : block_m_idx) * KTileRows;
        if constexpr (KernelTraits::KActRowTma) row0 = scheduler.act_row0();
        return {lo, hi, row0, row0 >= lo && row0 + KTileRows <= hi};
    }
    // D, gate and D scales are row-major with d_ld columns; for Batch, D is
    // [rows_per_batch, B * N] and batch b owns columns [b * N, (b + 1) * N).
    CUTLASS_DEVICE static int64_t batch_col0(
        Params const& p, TileScheduler<KernelTraits> const& scheduler) {
        if constexpr (KernelTraits::KernelType == KernelMode::Batch) {
            return (int64_t)scheduler.expert_idx() * (p.n / KAccColsPerOut);
        } else {
            return 0;
        }
    }
    CUTLASS_DEVICE static int64_t d_row(Params const& p, TileRows const& rows,
                                        int64_t row) {
        return (row - (int64_t)rows.lo) * p.d_ld;
    }
    CUTLASS_DEVICE static int64_t gate_row(Params const& p,
                                           TileRows const& rows, int64_t row) {
        return (row - (int64_t)rows.lo) * p.gate_ld;
    }
    // A loaded bf16x2 gate word; SigmoidGateMulQuant gates are logits, turned
    // into bf16 sigmoids while the tile's accumulator is still being computed.
    CUTLASS_DEVICE static void gate_act(uint32_t& g) {
        if constexpr (KernelTraits::KGateSigmoid) {
            const float2 f =
                __bfloat1622float2(reinterpret_cast<const __nv_bfloat162&>(g));
            const __nv_bfloat162 s =
                __floats2bfloat162_rn(sigmoid(f.x), sigmoid(f.y));
            g = reinterpret_cast<const uint32_t&>(s);
        }
    }
    CUTLASS_DEVICE static int64_t sf_offset(Params const& p,
                                            TileRows const& rows, int64_t row,
                                            int64_t col) {
        return mxfp8::sf_atom_offset(row - (int64_t)rows.lo,
                                     col / mxfp8::kGroup,
                                     p.d_ld / mxfp8::kGroup);
    }

    // R2G of one register tile, dropping elements outside rows.  A normal
    // store vector spans one M row, so the 256-bit store is kept.
    template <class TiledR2G, class Src, class Dst, class Coords>
    CUTLASS_DEVICE static void store_rows(TiledR2G const& tiled_r2g,
                                          Src const& src, Dst dst,
                                          Coords const& coords,
                                          TileRows const& rows);

    CUTLASS_DEVICE static void overlap_arrive(SharedStorage& shared_storage,
                                              int cta_v, int warp_group_idx);

    CUTLASS_DEVICE static float act(float x) {
        if constexpr (KernelTraits::KEpiOp == EpilogueOp::Sigmoid) {
            return sigmoid(x);
        } else {
            return x;
        }
    }

    CUTLASS_DEVICE static int pair_rank() {
        cute::Layout cluster_layout_vmnk =
            cute::tiled_divide(cute::make_layout(ClusterShape_MNK{}),
                               cute::make_tile(typename TiledMma::AtomThrID{}));
        return cute::get<0>(
            cluster_layout_vmnk.get_flat_coord(cute::block_rank_in_cluster()));
    }

    static constexpr uint32_t KEpiBarrier = 2;
    static constexpr int KStagedSmem = KernelTraits::KEpiStageOffset;
    static constexpr int KVec = sizeof(uint4);
    static constexpr bool KAct = KernelTraits::KEpiOp == EpilogueOp::Sigmoid;
    static constexpr bool KQuantD = KernelTraits::KQuantD;
    static constexpr bool KGateMul = KernelTraits::KGateMul;
    static constexpr bool KGlu = KernelTraits::KGlu;
    static constexpr int KAccColsPerOut = KernelTraits::KAccColsPerOut;
    static constexpr int KEpilogueWgs = KernelTraits::KEpilogueWarpGroupCount;

    template <int kVecs, class SfRow>
    struct PendingStore {
        uint4 row[kVecs];
        SfRow sf;
        uint8_t* row_dst[kVecs];
        uint8_t* sf_dst;
    };

    template <class TmemStorage>
    CUTLASS_DEVICE void epilogue_swap(Params const& epilogue_params,
                                      AccumulatorPipeline& acc_pipeline,
                                      SharedStorage& shared_storage,
                                      TmemStorage& tmem_storage, int warp_idx,
                                      TileScheduler<KernelTraits>& scheduler);

    template <class TmemStorage>
    CUTLASS_DEVICE void epilogue(Params const& epilogue_params,
                                 AccumulatorPipeline& acc_pipeline,
                                 BiasPipeline& bias_pipeline,
                                 SharedStorage& shared_storage,
                                 TmemStorage& tmem_storage, int warp_idx,
                                 TileScheduler<KernelTraits>& scheduler);
};

}  // namespace halops

#include "kernel/gemm/epilogue_params.cuh"
#include "kernel/gemm/kernel_epilogue.cuh"
#include "kernel/gemm/kernel_epilogue_load.cuh"
#include "kernel/gemm/kernel_epilogue_swap.cuh"
