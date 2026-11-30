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
typename CollectiveMainloop<KernelTraits>::Params
CollectiveMainloop<KernelTraits>::to_underlying_arguments(
    Arguments const& args) {
    int k = args.k;
    cute::Layout cluster_layout_vmnk =
        cute::tiled_divide(cute::make_layout(ClusterShape_MNK{}),
                           cute::make_tile(typename TiledMma::AtomThrID{}));
    cute::Layout cluster_layout_sfb_vmnk =
        cute::tiled_divide(cute::make_layout(ClusterShapeSfb{}),
                           cute::make_tile(typename TiledMma_SF::AtomThrID{}));

    cute::Tensor tensor_a = cute::make_tensor(
        cute::make_gmem_ptr(
            reinterpret_cast<typename TiledMma::ValTypeA const*>(args.ptr_a)),
        args.layout_A);

    cute::Tensor tensor_b = cute::make_tensor(
        cute::make_gmem_ptr(
            reinterpret_cast<typename TiledMma::ValTypeB const*>(args.ptr_b)),
        args.layout_B);

    cute::Tensor tensor_sfa = cute::make_tensor(args.ptr_sfa, args.layout_SFA);
    cute::Tensor tensor_sfb = cute::make_tensor(args.ptr_sfb, args.layout_SFB);

    TMALoad_A tma_load_A = cute::make_tma_atom_A_sm100(
        GmemTiledLoad{}, tensor_a,
        SmemLayoutA{}(cute::_, cute::_, cute::_, cute::Int<0>{}), TileShape{},
        TiledMma{}, cluster_layout_vmnk);

    TMALoad_B tma_load_B = cute::make_tma_atom_B_sm100(
        GmemTiledLoad{}, tensor_b,
        SmemLayoutB{}(cute::_, cute::_, cute::_, cute::Int<0>{}), TileShape{},
        TiledMma{}, cluster_layout_vmnk);

    TMALoad_SFA tma_load_sfa = cute::make_tma_atom_A_sm100<uint16_t>(
        GmemTiledLoad{}, tensor_sfa,
        SmemLayoutSFA{}(cute::_, cute::_, cute::_, cute::Int<0>{}), TileShape{},
        TiledMma{}, cluster_layout_vmnk);

    TMALoad_SFB tma_load_sfb{};
    if constexpr (!IsSfbUnaligned) {
        tma_load_sfb = cute::make_tma_atom_B_sm100<uint16_t>(
            GmemTiledLoadSfb{}, tensor_sfb,
            SmemLayoutSFB{}(cute::_, cute::_, cute::_, cute::Int<0>{}),
            TileShape_SF{}, TiledMma_SF{}, cluster_layout_sfb_vmnk);
    }

    const auto row_box_desc = [&](cute::TmaDescriptor& desc, const void* ptr,
                                  auto layout, int box_rows, const char* what) {
        EncodeTmaDesc<2>(&desc, CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr,
                         {static_cast<cuuint64_t>(k),
                          static_cast<cuuint64_t>(cute::size<0>(layout))},
                         {static_cast<cuuint64_t>(cute::stride<0>(layout))},
                         {static_cast<cuuint32_t>(KernelTraits::KBlockK),
                          static_cast<cuuint32_t>(box_rows)},
                         CU_TENSOR_MAP_SWIZZLE_128B, what);
    };
    cute::TmaDescriptor a_run_desc{};
    if constexpr (KernelTraits::KNarrowA) {
        const int rows = NarrowARows(args.m, args.num_experts);
        row_box_desc(a_run_desc, args.ptr_a, args.layout_A,
                     rows > 0 ? rows
                              : std::min<int>(cute::size<0>(args.layout_A),
                                              KernelTraits::KBlockM),
                     "narrow A");
    }
    cute::TmaDescriptor act_row_desc{};
    if constexpr (KernelTraits::KActRowTma) {
        row_box_desc(act_row_desc, args.ptr_b, args.layout_B,
                     KernelTraits::KBlockN / KernelTraits::KNumCTA,
                     "activation rows");
    }
    cute::TmaDescriptor sfb_run_desc{};
    if constexpr (IsSfbUnaligned) {
        const uint64_t k_blks = cute::size<1, 1>(args.layout_SFB);
        const uint64_t n_atoms = static_cast<uint64_t>(
            cute::ceil_div(cute::size<0>(args.layout_B), 128));
        EncodeTmaDesc<3>(
            &sfb_run_desc, CU_TENSOR_MAP_DATA_TYPE_UINT16, args.ptr_sfb,
            {kSfbAtomBytes / 2, k_blks,
             n_atoms * static_cast<uint64_t>(SwapAB ? 1 : args.num_experts)},
            {kSfbAtomBytes, k_blks * kSfbAtomBytes},
            {kSfbAtomBytes / 2, 1, KSfbAtoms}, CU_TENSOR_MAP_SWIZZLE_NONE,
            "SFB atom run");
    }

    return {args.layout_A,
            args.layout_B,
            args.layout_SFA,
            args.layout_SFB,
            tma_load_A,
            tma_load_B,
            tma_load_sfa,
            tma_load_sfb,
            sfb_run_desc,
            a_run_desc,
            act_row_desc,
            args.m,
            k,
            args.num_experts};
}

template <typename KernelTraits>
CUTLASS_HOST_DEVICE int CollectiveMainloop<KernelTraits>::NarrowARows(
    int m, int num_experts) {
    if constexpr (KernelTraits::KNarrowA) {
        const int rows =
            KernelTraits::KernelType == KernelMode::Batch ? m / num_experts : m;
        if (rows > 0 && rows < static_cast<int>(KernelTraits::KBlockM) &&
            (KernelTraits::KernelType != KernelMode::Batch ||
             rows % kNarrowARowAlign == 0)) {
            return rows;
        }
    }
    return 0;
}

template <typename KernelTraits>
CUTLASS_DEVICE uint32_t
CollectiveMainloop<KernelTraits>::TmaTransactionBytesABFor(int m,
                                                           int num_experts) {
    if constexpr (KernelTraits::KNarrowA) {
        const int rows = NarrowARows(m, num_experts);
        if (rows > 0) {
            return TmaTransactionBytesAB - TmaTransactionBytesAFull +
                   static_cast<uint32_t>(rows) * KernelTraits::KBlockK *
                       sizeof(TypeA);
        }
    }
    return TmaTransactionBytesAB;
}

template <typename KernelTraits>
template <class TmemStorage>
CUTLASS_DEVICE void CollectiveMainloop<KernelTraits>::set_tmem_offsets(
    TmemStorage& tmem_storage, uint32_t tmem_base_addr) {
    tmem_storage.tmem_accumulators.data() = tmem_base_addr;
    tmem_storage.tmem_SFA.data() = tmem_storage.tmem_accumulators.data().get() +
                                   cutlass::detail::find_tmem_tensor_col_offset(
                                       tmem_storage.tmem_accumulators);
    tmem_storage.tmem_SFB.data() =
        tmem_storage.tmem_SFA.data().get() +
        cutlass::detail::find_tmem_tensor_col_offset(tmem_storage.tmem_SFA);
}

}  // namespace halops
