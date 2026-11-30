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

#include "kernel/gemm/gemm_traits_mma.cuh"

namespace halops {

/** Shared-memory storage, pipelines and epilogue staging sizes derived from M.
 */
template <class M>
struct GemmSmemTraits : M {
    using M::AddBias;
    using M::HasAlpha;
    using M::IsPairUmma;
    using M::IsSfbRowShift;
    using M::KAccColsPerOut;
    using M::KBiasStages;
    using M::KBlockM;
    using M::KBlockN;
    using M::KEpilogueStages;
    using M::KEpilogueWarpGroupCount;
    using M::KernelType;
    using M::KGlu;
    using M::KIsFP4;
    using M::KMaxAlphaExperts;
    using M::KNumCTA;
    using M::KPrologueStages;
    using M::KQuantD;
    using M::SwapAB;
    using typename M::AtomThrShapeMNK;
    using typename M::ClusterShape_MNK;
    using typename M::EpilogueTile;
    using typename M::SmemLayoutA;
    using typename M::SmemLayoutB;
    using typename M::SmemLayoutSFA;
    using typename M::SmemLayoutSFB;
    using typename M::TypeA_Smem;
    using typename M::TypeB_Smem;
    using typename M::TypeC;
    using typename M::TypeD;
    using typename M::TypeSF;

    using StrideC = cute::Shape<int32_t, cute::_1, int32_t>;

    using EpilogueTile_M = decltype(cute::size<0>(EpilogueTile{}));
    using EpilogueTile_N = decltype(cute::size<1>(EpilogueTile{}));
    using SmemLayoutAtomC =
        decltype(sm100_get_epilogue_smem_swizzle_layout_atom<StrideC, TypeC,
                                                             EpilogueTile>());

    using SmemLayoutStageC = decltype(cute::tile_to_shape(
        SmemLayoutAtomC{}, cute::product_each(cute::shape(EpilogueTile{})),
        cute::Step<cute::_1, cute::_2>{}));
    constexpr static int StrideStageC = cute::cosize_v<SmemLayoutStageC>;
    using SmemLayoutC = decltype(cute::append<3>(
        SmemLayoutStageC{},
        cute::Layout<cute::Int<KEpilogueStages>, cute::Int<StrideStageC>>{}));

    using MainloopPipeline =
        cutlass::PipelineTmaUmmaAsync<KPrologueStages, ClusterShape_MNK,
                                      AtomThrShapeMNK>;
    using MainloopPipelineState = typename MainloopPipeline::PipelineState;
    using AccumulatorPipeline =
        cutlass::PipelineUmmaAsync<KEpilogueStages, AtomThrShapeMNK>;
    using AccumulatorPipelineState =
        typename AccumulatorPipeline::PipelineState;

    using SmemLayoutBiasC = decltype(cute::append<3>(
        SmemLayoutStageC{},
        cute::Layout<cute::Int<KBiasStages>, cute::Int<StrideStageC>>{}));

    using BiasPipeline = cutlass::PipelineTransactionAsync<KBiasStages>;
    using BiasPipelineState = typename BiasPipeline::PipelineState;

    struct SharedStorage {
        alignas(
            128) cute::ArrayEngine<TypeA_Smem, cute::cosize_v<SmemLayoutA>> A;
        alignas(
            128) cute::ArrayEngine<TypeB_Smem, cute::cosize_v<SmemLayoutB>> B;
        alignas(
            128) cute::ArrayEngine<TypeSF, cute::cosize_v<SmemLayoutSFA>> SFA;
        alignas(
            128) cute::ArrayEngine<TypeSF, cute::cosize_v<SmemLayoutSFB>> SFB;
        alignas(128) cute::ArrayEngine<
            TypeC, AddBias ? cute::cosize_v<SmemLayoutBiasC> : 0> C;

        alignas(16) float alpha[HasAlpha ? KMaxAlphaExperts : 0];

        alignas(16) cute::uint32_t tmem_base_ptr;

        CUTE_DEVICE constexpr auto tensor_sA() {
            return cute::make_tensor(cute::make_smem_ptr(A.begin()),
                                     SmemLayoutA{});
        }
        CUTE_DEVICE constexpr auto tensor_sB() {
            return cute::make_tensor(cute::make_smem_ptr(B.begin()),
                                     SmemLayoutB{});
        }
        CUTE_DEVICE constexpr auto tensor_sSFA() {
            return cute::make_tensor(cute::make_smem_ptr(SFA.begin()),
                                     SmemLayoutSFA{});
        }
        CUTE_DEVICE constexpr auto tensor_sSFB() {
            return cute::make_tensor(cute::make_smem_ptr(SFB.begin()),
                                     SmemLayoutSFB{});
        }
        CUTE_DEVICE constexpr auto tensor_sC() {
            return cute::make_tensor(cute::make_smem_ptr(C.begin()),
                                     SmemLayoutBiasC{});
        }

        typename BiasPipeline::SharedStorage bias_pipeline;

        using MainloopPipelineStorage =
            typename MainloopPipeline::SharedStorage;
        alignas(16) MainloopPipelineStorage mainloop;
        using AccumulatorPipelineStorage =
            typename AccumulatorPipeline::SharedStorage;
        alignas(16) AccumulatorPipelineStorage accumulator;

        alignas(8) typename cutlass::arch::ClusterBarrier::ValueType
            overlap_cluster_bar;

        static constexpr int KSfFullStages =
            IsSfbRowShift ? KPrologueStages : 1;
        alignas(8) typename cutlass::arch::ClusterTransactionBarrier::ValueType
            sf_full[KSfFullStages];
    };

    static constexpr bool KActRowTma =
        KernelType == KernelMode::Batch && SwapAB && IsPairUmma && !KIsFP4;
    static constexpr int KActRowAlign = std::gcd(KBlockN, mxfp8::kAtomRows);

    static constexpr int KCtaRows = KBlockM / KNumCTA;
    static constexpr int KEpiChunk =
        !SwapAB ? KCtaRows
        : KBlockN % (2 * GemmEpiTuning::kSwapEpiChunk) == 0
            ? GemmEpiTuning::kSwapEpiChunk
            : kMatRows;
    static constexpr int KEpiRowBytes =
        SwapAB ? KCtaRows * sizeof(TypeD) / KAccColsPerOut
               : mxfp8::kGroup * sizeof(TypeD);
    static constexpr int KSwapSfRowBytes = KCtaRows / mxfp8::kGroup;
    static constexpr int KSwapAmaxBytes = cutlass::NumWarpsPerWarpGroup *
                                          (KEpiChunk / kMatRows) * kQuad *
                                          sizeof(uint32_t);
    static constexpr int KEpiBufBytes =
        KEpiChunk * KEpiRowBytes +
        (SwapAB && KQuantD ? KEpiChunk * KSwapSfRowBytes : 0) +
        (SwapAB && KGlu ? KSwapAmaxBytes : 0);
    static constexpr int KSmemSwizzleAlign = 1024;
    static constexpr int KEpiStageOffset =
        cute::round_up((int)sizeof(SharedStorage), KSmemSwizzleAlign);
    static constexpr int KEpiStageBytes =
        KEpilogueWarpGroupCount * 2 * KEpiBufBytes;
    static constexpr bool KEpiStageFits =
        KEpiStageOffset + KEpiStageBytes <=
        cutlass::arch::sm100_smem_capacity_bytes;
    static constexpr bool KSwapStaged = SwapAB && KEpiStageFits;
    static constexpr int KSmemBytes = KSwapStaged || KQuantD
                                          ? KEpiStageOffset + KEpiStageBytes
                                          : (int)sizeof(SharedStorage);
};

/** Compile-time traits of one GEMM kernel instantiation. */
template <typename TypeA_ = cutlass::float_e4m3_t,
          typename TypeB_ = cutlass::float_e4m3_t,
          typename TypeC_ = cutlass::bfloat16_t,
          typename TypeD_ = cutlass::bfloat16_t,
          typename TypeSF_ = cutlass::float_ue4m3_t,
          typename TypeAccumulate_ = float,
          typename KernelConfig_ = GemmKernelConfig, bool NarrowA_ = false,
          bool UsePdl_ = false, int KMaxAlphaExperts_ = 256>
struct GemmKernelTraits
    : GemmSmemTraits<GemmMmaTraits<GemmTraitsBase<
          TypeA_, TypeB_, TypeC_, TypeD_, TypeSF_, TypeAccumulate_,
          KernelConfig_, NarrowA_, UsePdl_, KMaxAlphaExperts_>>> {
    static void print_args() {}
};

}  // namespace halops
