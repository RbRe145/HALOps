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

struct Fp8TileSpecs {
    static constexpr TileSpec kFp8_128x256 = {.block_m = 128,
                                              .block_n = 256,
                                              .block_k = 128,
                                              .main_stages = 4,
                                              .tmem_overlap = 16};
    static constexpr TileSpec kFp8_256x256_pair = {.block_m = 256,
                                                   .block_n = 256,
                                                   .block_k = 128,
                                                   .main_stages = 6,
                                                   .cluster_m = 2,
                                                   .tmem_overlap = 16};
    static constexpr TileSpec kFp8_256x128_pair = {.block_m = 256,
                                                   .block_n = 128,
                                                   .block_k = 128,
                                                   .main_stages = 8,
                                                   .cluster_m = 2,
                                                   .dense_only = true,
                                                   .batch = true};
    static constexpr TileSpec kFp8_128x128 = {.block_m = 128,
                                              .block_n = 128,
                                              .block_k = 128,
                                              .main_stages = 6,
                                              .dense_only = true,
                                              .batch = true};
    static constexpr TileSpec kFp8_256x192_pair_reg160 = {.block_m = 256,
                                                          .block_n = 192,
                                                          .block_k = 128,
                                                          .main_stages = 7,
                                                          .cluster_m = 2,
                                                          .epi_regs = 160,
                                                          .skip_fence = true,
                                                          .dense_only = true};
    static constexpr TileSpec kFp8_128x64x256_swap = {.block_m = 128,
                                                      .block_n = 64,
                                                      .block_k = 256,
                                                      .main_stages = 4,
                                                      .epi_stages = 7,
                                                      .swap_ab = true};
    static constexpr TileSpec kFp8_128x16x256_swap = {.block_m = 128,
                                                      .block_n = 16,
                                                      .block_k = 256,
                                                      .main_stages = 5,
                                                      .epi_stages = 7,
                                                      .swap_ab = true,
                                                      .dense_only = true,
                                                      .batch = true};
    static constexpr TileSpec kFp8_128x64 = {.block_m = 128,
                                             .block_n = 64,
                                             .block_k = 128,
                                             .main_stages = 9,
                                             .dense_only = true,
                                             .batch = true,
                                             .quant_stages = 8};
    static constexpr TileSpec kFp8_256x64_pair = {.block_m = 256,
                                                  .block_n = 64,
                                                  .block_k = 128,
                                                  .main_stages = 8,
                                                  .cluster_m = 2,
                                                  .dense_only = true};
    static constexpr TileSpec kFp8_128x224 = {.block_m = 128,
                                              .block_n = 224,
                                              .block_k = 128,
                                              .main_stages = 4,
                                              .epi_regs = 160};
    static constexpr TileSpec kFp8_256x224_pair_reg160 = {.block_m = 256,
                                                          .block_n = 224,
                                                          .block_k = 128,
                                                          .main_stages = 7,
                                                          .cluster_m = 2,
                                                          .epi_regs = 160,
                                                          .skip_fence = true};
    static constexpr TileSpec kFp8_256x224_pair_reg160_swizzle = {
        .block_m = 256,
        .block_n = 224,
        .block_k = 128,
        .main_stages = 7,
        .cluster_m = 2,
        .epi_regs = 160,
        .skip_fence = true,
        .swizzle = true,
        .dense_only = true};
    static constexpr TileSpec kFp8_256x160_pair_swap = {.block_m = 256,
                                                        .block_n = 160,
                                                        .block_k = 128,
                                                        .main_stages = 7,
                                                        .cluster_m = 2,
                                                        .swap_ab = true,
                                                        .dense_only = true,
                                                        .batch = true};
    static constexpr TileSpec kFp8_256x192_pair_swap = {.block_m = 256,
                                                        .block_n = 192,
                                                        .block_k = 128,
                                                        .main_stages = 6,
                                                        .cluster_m = 2,
                                                        .swap_ab = true,
                                                        .dense_only = true,
                                                        .batch = true};
    static constexpr TileSpec kFp8_256x224_pair_swap = {.block_m = 256,
                                                        .block_n = 224,
                                                        .block_k = 128,
                                                        .main_stages = 6,
                                                        .cluster_m = 2,
                                                        .swap_ab = true,
                                                        .dense_only = true,
                                                        .batch = true};
    static constexpr TileSpec kFp8_256x128_bias = {.block_m = 256,
                                                   .block_n = 128,
                                                   .block_k = 128,
                                                   .main_stages = 6,
                                                   .epi_stages = 3,
                                                   .cluster_m = 2,
                                                   .bias = true,
                                                   .searchable = false};
};

}  // namespace halops
