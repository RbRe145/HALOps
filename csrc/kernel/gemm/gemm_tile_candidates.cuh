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

#include "kernel/gemm/gemm_tile_fp4.cuh"
#include "kernel/gemm/gemm_tile_fp8.cuh"

namespace halops {

struct GemmTileSpecs : Fp8TileSpecs, Fp4TileSpecs {};

inline constexpr std::array<TileSpec, 16> kFp8Tiles = {
    GemmTileSpecs::kFp8_128x256,
    GemmTileSpecs::kFp8_256x256_pair,
    GemmTileSpecs::kFp8_256x128_pair,
    GemmTileSpecs::kFp8_128x128,
    GemmTileSpecs::kFp8_256x192_pair_reg160,
    GemmTileSpecs::kFp8_128x64x256_swap,
    GemmTileSpecs::kFp8_128x16x256_swap,
    GemmTileSpecs::kFp8_128x64,
    GemmTileSpecs::kFp8_256x64_pair,
    GemmTileSpecs::kFp8_128x224,
    GemmTileSpecs::kFp8_256x224_pair_reg160,
    GemmTileSpecs::kFp8_256x224_pair_reg160_swizzle,
    GemmTileSpecs::kFp8_256x128_bias,
    GemmTileSpecs::kFp8_256x160_pair_swap,
    GemmTileSpecs::kFp8_256x192_pair_swap,
    GemmTileSpecs::kFp8_256x224_pair_swap,
};

inline constexpr std::array<TileSpec, 10> kFp4Tiles = {
    GemmTileSpecs::kFp4_128x256,
    GemmTileSpecs::kFp4_128x256_reg160,
    GemmTileSpecs::kFp4_128x64x512_swap,
    GemmTileSpecs::kFp4_128x64x512_swap_reg160,
    GemmTileSpecs::kFp4_128x32x256_swap,
    GemmTileSpecs::kFp4_128x16x256_swap_reg160,
    GemmTileSpecs::kFp4_128x128x256_swap,
    GemmTileSpecs::kFp4_256x128_pair,
    GemmTileSpecs::kFp4_256x256_pair,
    GemmTileSpecs::kFp4_256x256_pair_reg160,
};

inline constexpr std::array<TileSpec, 3> kW4a8Tiles = {
    GemmTileSpecs::kW4a8_256x256x256_pair,
    GemmTileSpecs::kW4a8_128x256x256,
    GemmTileSpecs::kW4a8_128x64x256_swap,
};

template <MmaKind Kind>
struct CandidateTiles;
template <>
struct CandidateTiles<MmaKind::MXFP8> {
    static constexpr const auto& tiles = kFp8Tiles;
};
template <>
struct CandidateTiles<MmaKind::NVFP4> {
    static constexpr const auto& tiles = kFp4Tiles;
};
template <>
struct CandidateTiles<MmaKind::MXFP4> {
    static constexpr const auto& tiles = kFp4Tiles;
};
template <>
struct CandidateTiles<MmaKind::MXFP8FP4> {
    static constexpr const auto& tiles = kW4a8Tiles;
};

}  // namespace halops
