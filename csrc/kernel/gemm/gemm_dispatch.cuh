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

#include <array>
#include <cstddef>
#include <utility>

#include "kernel/gemm/gemm_kernel.cuh"
#include "kernel/gemm/gemm_shape.cuh"
#include "kernel/gemm/gemm_tile.cuh"
#include "kernel/gemm/gemm_tile_pick.cuh"

namespace halops {

// Dispatch
using TileLauncher = void (*)(GemmParams&, const GemmShape&, cudaStream_t);

template <MmaKind Kind, KernelMode Mode, std::size_t I, EpilogueOp Op>
void LaunchTile(GemmParams& params, const GemmShape& shape,
                cudaStream_t stream) {
    constexpr TileSpec S = CandidateTiles<Kind>::tiles[I];
    if constexpr (TileAllowedFor(S, Mode) &&
                  (!IsQuantOp(Op) ||
                   (Kind == MmaKind::MXFP8 && S.quantizes()))) {
        using T = MmaTraits<Kind>;
        using TypeD = cute::conditional_t<IsQuantOp(Op), cutlass::float_e4m3_t,
                                          typename T::Output>;

        using OpA = cute::conditional_t<S.swap_ab, typename T::OperandB,
                                        typename T::OperandA>;
        using OpB = cute::conditional_t<S.swap_ab, typename T::OperandA,
                                        typename T::OperandB>;
        gemm_impl<OpA, OpB, typename T::Output, TypeD, typename T::Scale, float,
                  MakeTile<Kind, Mode, S, Op>>(params, shape.sm_count, stream);
    }
}

template <MmaKind Kind, KernelMode Mode, EpilogueOp Op, std::size_t... I>
constexpr std::array<TileLauncher, sizeof...(I)> MakeTileLaunchers(
    std::index_sequence<I...>) {
    return {&LaunchTile<Kind, Mode, I, Op>...};
}

template <MmaKind Kind, KernelMode Mode, EpilogueOp Op>
struct TileLaunchers {
    static constexpr auto kTable = MakeTileLaunchers<Kind, Mode, Op>(
        std::make_index_sequence<CandidateTiles<Kind>::tiles.size()>{});
};

template <KernelMode Mode, MmaKind Kind, EpilogueOp Op = EpilogueOp::Identity>
void LaunchCfg(GemmParams& params, GemmShape shape, cudaStream_t stream) {
    shape.op = Op;
    constexpr auto& candidates = CandidateTiles<Kind>::tiles;
    const int pick =
        PickTile(candidates.data(), static_cast<int>(candidates.size()), Kind,
                 shape, Mode);
    TORCH_CHECK(pick >= 0, "No ", ModeName(Mode), " ", MmaTraits<Kind>::kName,
                " tile for M=", shape.m, " (grid M=", shape.m_grid,
                "), N=", shape.n, ", K=", shape.k,
                shape.has_bias ? ", with bias" : "");
    TileLaunchers<Kind, Mode, Op>::kTable[pick](params, shape, stream);
}

}  // namespace halops
