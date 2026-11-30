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

#include <span>

#include "kernel/gemm/gemm_shape.cuh"
#include "kernel/gemm/gemm_tile.cuh"

namespace halops {

// When the shape matches, skip the cost model and use this
// tile.
struct TileOverride {
    bool (*matches)(const GemmShape&);
    TileSpec tile;
};

struct OverridePlan {
    static constexpr TileOverride kDenseFp8[] = {
        {[](const GemmShape& s) {
             return s.m == 1024 && s.n == 4096 && s.k >= 1024 && s.k <= 2048 &&
                    WaveFill(GemmTileSpecs::kFp8_128x224, s) == 1.0;
         },
         GemmTileSpecs::kFp8_128x224},
        {[](const GemmShape& s) {
             return s.m == 8192 && s.n == 4096 && s.k == 1536 &&
                    WaveFill(GemmTileSpecs::kFp8_256x224_pair_reg160, s) == 1.0;
         },
         GemmTileSpecs::kFp8_256x224_pair_reg160},
        {[](const GemmShape& s) {
             return s.m <= 16 && s.n >= 8192 && s.k >= 4096;
         },
         GemmTileSpecs::kFp8_128x16x256_swap},
    };

    static constexpr TileOverride kBatchFp8[] = {
        {[](const GemmShape& s) { return s.m_grid <= 16; },
         GemmTileSpecs::kFp8_128x16x256_swap},
    };

    static constexpr TileOverride kDenseFp4[] = {
        {[](const GemmShape& s) { return s.m == 128 && s.n >= 16384; },
         GemmTileSpecs::kFp4_128x256},
        {[](const GemmShape& s) {
             if (s.m < 4096 || s.n > 4096) {
                 return false;
             }
             const int units = s.sm_count / 2;
             const int grid_tiles = CeilDiv(s.m_grid, 256) * CeilDiv(s.n, 128);
             return units > 0 && CeilDiv(grid_tiles, units) <= 8;
         },
         GemmTileSpecs::kFp4_256x128_pair},
        {[](const GemmShape& s) { return s.m <= 16; },
         GemmTileSpecs::kFp4_128x16x256_swap_reg160},
        {[](const GemmShape& s) { return s.m > 16 && s.m <= 32; },
         GemmTileSpecs::kFp4_128x32x256_swap},
        {[](const GemmShape& s) { return s.m > 32 && s.m <= 64; },
         GemmTileSpecs::kFp4_128x64x512_swap_reg160},
        {[](const GemmShape& s) {
             return s.m > 64 && s.m <= 128 && s.m % 64 != 0;
         },
         GemmTileSpecs::kFp4_128x128x256_swap},
        {[](const GemmShape& s) {
             return s.m > 64 && s.m <= 128 && s.n >= 8192;
         },
         GemmTileSpecs::kFp4_128x64x512_swap_reg160},
        {[](const GemmShape& s) { return s.m > 64 && s.m <= 128; },
         GemmTileSpecs::kFp4_128x64x512_swap},
        {[](const GemmShape& s) {
             return s.m > 128 && s.m <= 2048 && s.n >= 1536 && s.n <= 4096;
         },
         GemmTileSpecs::kFp4_256x128_pair},
        {[](const GemmShape& s) {
             return s.m > 128 && s.m <= 2048 && s.n <= 8192;
         },
         GemmTileSpecs::kFp4_128x256_reg160},
        {[](const GemmShape& s) { return s.m > 128 && s.m <= 2048; },
         GemmTileSpecs::kFp4_256x256_pair_reg160},
        {[](const GemmShape& s) { return s.m > 2048; },
         GemmTileSpecs::kFp4_256x256_pair_reg160},
    };
};

inline std::span<const TileOverride> Overrides(MmaKind kind, KernelMode mode) {
    if (mode == KernelMode::Batch && kind == MmaKind::MXFP8) {
        return OverridePlan::kBatchFp8;
    }
    if (mode != KernelMode::Dense) {
        return {};
    }
    switch (kind) {
        case MmaKind::MXFP8:
            return OverridePlan::kDenseFp8;
        case MmaKind::NVFP4:
        case MmaKind::MXFP4:
            return OverridePlan::kDenseFp4;
        case MmaKind::BF16:
            break;
    }
    return {};
}

}  // namespace halops
