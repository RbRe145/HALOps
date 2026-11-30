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

#include "kernel/gemm/gemm_tile_types.cuh"

namespace halops {

struct Fp4TileSpecs {
    static constexpr TileSpec kFp4_128x256 = {.block_m = 128,
                                              .block_n = 256,
                                              .block_k = 256,
                                              .main_stages = 4,
                                              .tmem_overlap = 48};
    static constexpr TileSpec kFp4_128x256_reg160 = {.block_m = 128,
                                                     .block_n = 256,
                                                     .block_k = 256,
                                                     .main_stages = 4,
                                                     .tmem_overlap = 48,
                                                     .epi_regs = 160,
                                                     .skip_fence = true,
                                                     .dense_only = true};
    static constexpr TileSpec kFp4_128x64x512_swap = {.block_m = 128,
                                                      .block_n = 64,
                                                      .block_k = 512,
                                                      .main_stages = 4,
                                                      .epi_stages = 7,
                                                      .swap_ab = true};
    static constexpr TileSpec kFp4_128x64x512_swap_reg160 = {
        .block_m = 128,
        .block_n = 64,
        .block_k = 512,
        .main_stages = 4,
        .epi_stages = 7,
        .epi_regs = 160,
        .swap_ab = true,
        .skip_fence = true,
        .dense_only = true};
    static constexpr TileSpec kFp4_128x32x256_swap = {.block_m = 128,
                                                      .block_n = 32,
                                                      .block_k = 256,
                                                      .main_stages = 9,
                                                      .epi_stages = 7,
                                                      .swap_ab = true,
                                                      .dense_only = true};
    static constexpr TileSpec kFp4_128x16x256_swap_reg160 = {
        .block_m = 128,
        .block_n = 16,
        .block_k = 256,
        .main_stages = 10,
        .epi_stages = 7,
        .epi_regs = 160,
        .swap_ab = true,
        .skip_fence = true,
        .dense_only = true};
    static constexpr TileSpec kFp4_128x128x256_swap = {.block_m = 128,
                                                       .block_n = 128,
                                                       .block_k = 256,
                                                       .main_stages = 6,
                                                       .epi_stages = 3,
                                                       .swap_ab = true,
                                                       .dense_only = true};
    static constexpr TileSpec kFp4_256x128_pair = {.block_m = 256,
                                                   .block_n = 128,
                                                   .block_k = 256,
                                                   .main_stages = 8,
                                                   .epi_stages = 3,
                                                   .cluster_m = 2,
                                                   .dense_only = true};
    static constexpr TileSpec kFp4_256x256_pair = {.block_m = 256,
                                                   .block_n = 256,
                                                   .block_k = 256,
                                                   .main_stages = 5,
                                                   .cluster_m = 2,
                                                   .tmem_overlap = 48};
    static constexpr TileSpec kFp4_256x256_pair_reg160 = {.block_m = 256,
                                                          .block_n = 256,
                                                          .block_k = 256,
                                                          .main_stages = 5,
                                                          .cluster_m = 2,
                                                          .tmem_overlap = 48,
                                                          .epi_regs = 160,
                                                          .skip_fence = true,
                                                          .dense_only = true};

    static constexpr TileSpec kW4a8_256x256x256_pair = {.block_m = 256,
                                                        .block_n = 256,
                                                        .block_k = 256,
                                                        .main_stages = 2,
                                                        .epi_stages = 2,
                                                        .cluster_m = 2,
                                                        .tmem_overlap = 48};
    static constexpr TileSpec kW4a8_128x256x256 = {.block_m = 128,
                                                   .block_n = 256,
                                                   .block_k = 256,
                                                   .main_stages = 2,
                                                   .epi_stages = 2,
                                                   .tmem_overlap = 48};
    static constexpr TileSpec kW4a8_128x64x256_swap = {.block_m = 128,
                                                       .block_n = 64,
                                                       .block_k = 256,
                                                       .main_stages = 4,
                                                       .epi_stages = 7,
                                                       .swap_ab = true};
};

}  // namespace halops
