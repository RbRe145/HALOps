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
#include "kernel/gemm/gemm_tile.cuh"
#include "kernel/gemm/utils.cuh"

namespace halops {

/** Types, tile geometry and epilogue copy ops derived from a kernel config. */
template <typename TypeA_ = cutlass::float_e4m3_t,
          typename TypeB_ = cutlass::float_e4m3_t,
          typename TypeC_ = cutlass::bfloat16_t,
          typename TypeD_ = cutlass::bfloat16_t,
          typename TypeSF_ = cutlass::float_ue4m3_t,
          typename TypeAccumulate_ = float,
          typename KernelConfig_ = GemmKernelConfig, bool NarrowA_ = false,
          bool UsePdl_ = false, int KMaxAlphaExperts_ = 0>
struct GemmTraitsBase {
    using TypeA = TypeA_;
    using TypeB = TypeB_;
    using TypeC = TypeC_;
    using TypeD = TypeD_;
    using TypeSF = TypeSF_;
    using TypeAccumulate = TypeAccumulate_;

    static constexpr KernelMode KernelType = KernelConfig_::KernelType;
    static constexpr int KPrologueStages = KernelConfig_::KPrologueStages;
    static constexpr int KEpilogueStages = KernelConfig_::KEpilogueStages;
    static constexpr int KTmemOverlapCols = KernelConfig_::KTmemOverlapCols;
    static constexpr bool UseTileSwizzle = KernelConfig_::UseTileSwizzle;
    static constexpr int KBlockM = KernelConfig_::KBlockM;
    static constexpr int KBlockN = KernelConfig_::KBlockN;
    static constexpr int KBlockK = KernelConfig_::KBlockK;
    static constexpr bool AddBias = KernelConfig_::AddBias;
    static constexpr bool SwapAB = KernelConfig_::SwapAB;
    static constexpr bool HasAlpha = KernelConfig_::HasAlpha;
    static constexpr bool KDenseW8A8MXFP8 =
        KernelType == KernelMode::Dense && !AddBias && !KernelConfig_::KIsFP4;
    static constexpr bool KIsDense =
        KernelType == KernelMode::Dense && !AddBias;
    static constexpr int KMaxAlphaExperts = KMaxAlphaExperts_;
    static constexpr bool IsPairUmma = KernelConfig_::IsPairUmma;
    static constexpr int KNumCTA = IsPairUmma ? 2 : 1;
    static constexpr int KClusterM = KernelConfig_::KClusterM;
    static constexpr int KClusterN = KernelConfig_::KClusterN;
    static constexpr bool KSwapSfbRun = KernelConfig_::KSwapSfbRun;
    static constexpr int KBiasStages = KernelConfig_::KBiasStages;
    static constexpr bool KIsFP4 = KernelConfig_::KIsFP4;
    static constexpr bool KNarrowA =
        NarrowA_ &&
        (KDenseW8A8MXFP8 || (KernelType == KernelMode::Batch && !AddBias)) &&
        !SwapAB && !IsPairUmma && !KernelConfig_::KIsFP4 && KBlockK == 128;
    static constexpr bool KUsePdl = UsePdl_;
    static constexpr int KMmaK = KIsFP4 ? 64 : 32;
    static constexpr int kItersK = KBlockK / KMmaK;
    static constexpr bool KBFp4Unpack =
        !KIsFP4 && cute::sizeof_bits_v<TypeB> == 4;
    using TypeB_Mma =
        cute::conditional_t<KBFp4Unpack,
                            cutlass::detail::float_e2m1_unpacksmem_t, TypeB>;
    using TypeB_Smem = cute::conditional_t<KBFp4Unpack, uint8_t, TypeB>;
    static constexpr bool KAFp4Unpack =
        !KIsFP4 && cute::sizeof_bits_v<TypeA> == 4;
    using TypeA_Mma =
        cute::conditional_t<KAFp4Unpack,
                            cutlass::detail::float_e2m1_unpacksmem_t, TypeA>;
    using TypeA_Smem = cute::conditional_t<KAFp4Unpack, uint8_t, TypeA>;
    static constexpr EpilogueOp KEpiOp = KernelConfig_::KEpiOp;
    static constexpr bool KQuantD = IsQuantOp(KEpiOp);
    static constexpr bool KGateSigmoid =
        KEpiOp == EpilogueOp::SigmoidGateMulQuant;
    static constexpr bool KGateMul =
        KEpiOp == EpilogueOp::GateMulQuant || KGateSigmoid;
    static constexpr bool KGlu = KEpiOp == EpilogueOp::SituQuant;
    static constexpr int KAccColsPerOut = KGlu ? 2 : 1;
    static constexpr int KQuantAccCols = KAccColsPerOut * mxfp8::kGroup;
    static constexpr int KEpilogueWarpGroupCount =
        (SwapAB && !KQuantD) ||
                (KQuantD && !SwapAB && KBlockN < 2 * KQuantAccCols)
            ? 1
            : 2;
    static constexpr int KEpilogueWarpStartId = 0;
    static constexpr int KEpilogueWarpEndId = KEpilogueWarpGroupCount * 4 - 1;
    static constexpr int KLoadABWarpId = KEpilogueWarpEndId + 1;
    static constexpr int KMmaWarpId = KLoadABWarpId + 1;
    static constexpr int KLoadCWarpId = KMmaWarpId + 1;
    static constexpr int KNumWarp = get_num_warps(KLoadCWarpId, AddBias);
    static constexpr int KThreads = 32 * KNumWarp;
    static constexpr int KNumRegsEpilogue = KernelConfig_::KNumRegsEpilogue;
    static constexpr bool SkipTmemFence = KernelConfig_::SkipTmemFence;
    static constexpr int KNumRegsOther = 88;

    using TileShape =
        cute::Shape<cute::Int<KBlockM>, cute::Int<KBlockN>, cute::Int<KBlockK>>;
    using ClusterShape_MNK =
        cute::Shape<cute::Int<KClusterM>, cute::Int<KClusterN>, cute::Int<1>>;
    using EpilogueTile =
        cute::Shape<cute::Int<KBlockM / KNumCTA>, cute::Int<KBlockN>>;
    static constexpr int KEpiComputeN = KBlockN / KEpilogueWarpGroupCount;
    using EpiComputeTile =
        cute::Shape<cute::Int<KBlockM / KNumCTA>, cute::Int<KEpiComputeN>>;
    static constexpr bool KEpiComputeNHasAtom =
        KEpiComputeN == 128 || KEpiComputeN == 64 || KEpiComputeN == 32 ||
        KEpiComputeN == 16 || KEpiComputeN == 8;
    static constexpr int KSubTileN =
        (KTmemOverlapCols == 0 && KEpiComputeNHasAtom) ? KEpiComputeN : 16;
    using OverlapComputeTile = cute::conditional_t<
        KSubTileN == KEpiComputeN, EpiComputeTile,
        cute::Shape<cute::Int<KBlockM / KNumCTA>, cute::Int<KSubTileN>>>;
    static constexpr int KSubTilesPerWG = KEpiComputeN / KSubTileN;
    static constexpr int KOverlapSubCount = KTmemOverlapCols / KSubTileN;
    static constexpr bool KOverlapSingleLoad =
        (KTmemOverlapCols > 0) &&
        (KTmemOverlapCols == 16 || KTmemOverlapCols == 32 ||
         KTmemOverlapCols == 64 || KTmemOverlapCols == 128);

    using CopyOpT2R = cute::conditional_t<
        KEpiComputeN == 128, cute::SM100_TMEM_LOAD_32dp32b128x,
        cute::conditional_t<
            KEpiComputeN == 64, cute::SM100_TMEM_LOAD_32dp32b64x,
            cute::conditional_t<
                KEpiComputeN == 32, cute::SM100_TMEM_LOAD_32dp32b32x,
                cute::conditional_t<KEpiComputeN == 8,
                                    cute::SM100_TMEM_LOAD_32dp32b8x,
                                    cute::SM100_TMEM_LOAD_32dp32b16x>>>>;
    using CopyOpT2R_Sub =
        cute::conditional_t<KSubTileN == KEpiComputeN, CopyOpT2R,
                            cute::SM100_TMEM_LOAD_32dp32b16x>;

    static constexpr int KSFVecSize = KernelConfig_::KSfVecSize;
};

}  // namespace halops
