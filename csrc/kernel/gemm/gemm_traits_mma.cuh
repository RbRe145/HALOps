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

#include "kernel/gemm/gemm_traits_base.cuh"

namespace halops {

/** MMA atoms, scale-factor tiling and smem layouts derived from Base. */
template <class Base>
struct GemmMmaTraits : Base {
    using Base::AddBias;
    using Base::KBlockK;
    using Base::KBlockM;
    using Base::KBlockN;
    using Base::KIsFP4;
    using Base::KLoadCWarpId;
    using Base::KNumCTA;
    using Base::KNumWarp;
    using Base::KPrologueStages;
    using Base::KSFVecSize;
    using Base::KSwapSfbRun;
    using Base::SwapAB;
    using typename Base::TileShape;
    using typename Base::TypeA_Mma;
    using typename Base::TypeA_Smem;
    using typename Base::TypeAccumulate;
    using typename Base::TypeB_Mma;
    using typename Base::TypeB_Smem;
    using typename Base::TypeSF;

    using MMA_T = cute::conditional_t<
        KIsFP4,
        cute::conditional_t<
            KNumCTA == 1,
            cute::SM100_MMA_MXF4_SS<TypeA_Mma, TypeB_Mma, TypeAccumulate,
                                    TypeSF, cute::get<0>(TileShape{}),
                                    cute::get<1>(TileShape{}), KSFVecSize,
                                    cute::UMMA::Major::K, cute::UMMA::Major::K>,
            cute::SM100_MMA_MXF4_2x1SM_SS<
                TypeA_Mma, TypeB_Mma, TypeAccumulate, TypeSF,
                cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                KSFVecSize, cute::UMMA::Major::K, cute::UMMA::Major::K>>,
        cute::conditional_t<
            KNumCTA == 1,
            cute::SM100_MMA_MXF8F6F4_SS<
                TypeA_Mma, TypeB_Mma, TypeAccumulate, TypeSF,
                cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                cute::UMMA::Major::K, cute::UMMA::Major::K>,
            cute::SM100_MMA_MXF8F6F4_2x1SM_SS<
                TypeA_Mma, TypeB_Mma, TypeAccumulate, TypeSF,
                cute::get<0>(TileShape{}), cute::get<1>(TileShape{}),
                cute::UMMA::Major::K, cute::UMMA::Major::K>>>;
    using TiledMma = decltype(cute::make_tiled_mma(MMA_T{}));

    CUTE_STATIC_ASSERT_V(cute::evenly_divides(TileShape{},
                                              cute::tile_shape(TiledMma{})),
                         "Static cluster shape used: TileShape should be "
                         "evenly divided by TiledMma");

    using MMA_SF_T = cute::conditional_t<
        SwapAB || KBlockN % 128 == 0, typename TiledMma::MMA_ScaleFactor,
        cute::conditional_t<
            KIsFP4,
            cute::SM100_MMA_MXF4_SS<TypeA_Mma, TypeB_Mma, TypeAccumulate,
                                    TypeSF, KBlockM / KNumCTA, 128, KSFVecSize,
                                    cute::UMMA::Major::K, cute::UMMA::Major::K>,
            cute::SM100_MMA_MXF8F6F4_SS<
                TypeA_Mma, TypeB_Mma, TypeAccumulate, TypeSF, KBlockM / KNumCTA,
                128, cute::UMMA::Major::K, cute::UMMA::Major::K>>>;
    using TiledMma_SF = cute::TiledMMA<
        cute::MMA_Atom<MMA_SF_T>,
        cute::Layout<cute::Shape<cute::_1, cute::_1, cute::_1>>,
        cute::Tile<cute::Underscore, cute::Underscore, cute::Underscore>>;

    using AtomThrShapeMNK =
        cute::Shape<decltype(cute::shape<0>(
                        typename TiledMma::ThrLayoutVMNK{})),
                    cute::_1, cute::_1>;
    using CtaShape_MNK =
        decltype(cute::shape_div(TileShape{}, AtomThrShapeMNK{}));

    static constexpr uint32_t SFVectorSize = TiledMma::SFVecSize;
    using Sm1xxBlkScaledConfig =
        cutlass::detail::Sm1xxBlockScaledConfig<SFVectorSize>;
    using Blk_MN = typename Sm1xxBlkScaledConfig::Blk_MN;
    static constexpr bool IsCtaNSmall =
        cute::size<1>(CtaShape_MNK{}) < Blk_MN{};
    static constexpr int IsCtaN64 = cute::size<1>(CtaShape_MNK{}) == 64;
    static constexpr bool IsSfbUnaligned = !KIsFP4 &&
                                           (!SwapAB || KSwapSfbRun) &&
                                           KBlockN > 128 && KBlockN % 128 != 0;
    static_assert(!IsSfbUnaligned || KBlockN % 32 == 0,
                  "unaligned SFB tiles need KBlockN % 32 == 0");
    static constexpr bool IsSfbRowShift =
        IsSfbUnaligned && KBlockN % GemmEpiTuning::kSfbRowShiftAlign != 0;
    static constexpr int KSfbTransposeWarpId = KLoadCWarpId;
    static constexpr int KSfbTransposeWarps = KNumWarp - KSfbTransposeWarpId;
    static_assert(!IsSfbRowShift || (!AddBias && KSfbTransposeWarps >= 1),
                  "the 224-column SFB rewrite needs the idle bias-loader warp");
    static constexpr int KSfbMaxOffset =
        !IsSfbUnaligned ? 0 : (KBlockN % 64 == 0 ? 64 : 96);
    static constexpr int KSfbLoadN =
        (KBlockN + KSfbMaxOffset + 127) / 128 * 128;
    static constexpr int KSfbAtoms = KSfbLoadN / 128;
    static_assert(!IsSfbRowShift || KSfbLoadN >= KBlockN + 32,
                  "the 224-column window must have room for the 32-row shift");
    static int constexpr CTA_N_SF =
        IsSfbUnaligned
            ? KSfbLoadN
            : int(cutlass::ceil_div(cute::size<1>(CtaShape_MNK{}), Blk_MN{}) *
                  Blk_MN{});

    using TileShape_SF = decltype(cute::make_shape(
        cute::get<0>(CtaShape_MNK{}),
        cute::Int<CTA_N_SF>{} *
            cute::shape<2>(typename TiledMma::ThrLayoutVMNK()),
        cute::get<2>(TileShape{})));
    using MmaShapeA_MK = decltype(cute::partition_shape_A(
        TiledMma{}, cute::make_shape(cute::size<0>(TileShape{}),
                                     cute::size<2>(TileShape{}))));
    using MmaShapeB_NK = decltype(cute::partition_shape_B(
        TiledMma{}, cute::make_shape(cute::size<1>(TileShape{}),
                                     cute::size<2>(TileShape{}))));
    using BlockTileA_M = decltype(cute::size<0, 0>(MmaShapeA_MK{}) *
                                  cute::size<1>(MmaShapeA_MK{}));
    using BlockTileA_K = decltype(cute::size<0, 1>(MmaShapeA_MK{}) *
                                  cute::size<2>(MmaShapeA_MK{}));
    using BlockTileB_N = decltype(cute::size<0, 0>(MmaShapeB_NK{}) *
                                  cute::size<1>(MmaShapeB_NK{}));
    using BlockTileB_K = decltype(cute::size<0, 1>(MmaShapeB_NK{}) *
                                  cute::size<2>(MmaShapeB_NK{}));

    using SmemLayoutAtomA =
        decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
                 cute::UMMA::Major::K, TypeA_Smem, BlockTileA_M,
                 BlockTileA_K>());
    using SmemLayoutAtomB =
        decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
                 cute::UMMA::Major::K, TypeB_Smem, BlockTileB_N,
                 BlockTileB_K>());

    using SmemLayoutA = decltype(cute::UMMA::tile_to_mma_shape(
        SmemLayoutAtomA{},
        cute::append(MmaShapeA_MK{}, cute::Int<KPrologueStages>{}),
        cute::Step<cute::_1, cute::_2, cute::_3>{}));
    using SmemLayoutB = decltype(cute::UMMA::tile_to_mma_shape(
        SmemLayoutAtomB{},
        cute::append(MmaShapeB_NK{}, cute::Int<KPrologueStages>{}),
        cute::Step<cute::_1, cute::_2, cute::_3>{}));

    using LayoutSFA = decltype(Sm1xxBlkScaledConfig::deduce_layoutSFA());
    using LayoutSFB = decltype(Sm1xxBlkScaledConfig::deduce_layoutSFB());

    using SmemLayoutAtomSFA =
        decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFA(TiledMma{},
                                                             TileShape{}));
    using SmemLayoutAtomSFB =
        decltype(Sm1xxBlkScaledConfig::deduce_smem_layoutSFB(
            TiledMma{}, cute::Shape<cute::Int<KBlockM>, cute::Int<CTA_N_SF>,
                                    cute::Int<KBlockK>>{}));

    using SmemLayoutSFA = decltype(cute::make_layout(
        cute::append(cute::shape(SmemLayoutAtomSFA{}),
                     cute::Int<KPrologueStages>{}),
        cute::append(cute::stride(SmemLayoutAtomSFA{}),
                     cute::size(cute::filter_zeros(SmemLayoutAtomSFA{})))));

    using SmemLayoutSFB = decltype(cute::make_layout(
        cute::append(cute::shape(SmemLayoutAtomSFB{}),
                     cute::Int<KPrologueStages>{}),
        cute::append(cute::stride(SmemLayoutAtomSFB{}),
                     cute::size(cute::filter_zeros(SmemLayoutAtomSFB{})))));
};

}  // namespace halops
