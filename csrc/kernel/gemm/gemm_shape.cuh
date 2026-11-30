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

#include "kernel/gemm/gemm_tile.cuh"

namespace halops {

// Shape of one launch: m is the rows one expert contributes (what a tile's M
// has to divide), m_grid the rows the grid covers.
struct GemmShape {
    int m;
    int n;
    int k;
    int m_grid;
    int sm_count;
    bool has_bias;
    EpilogueOp op = EpilogueOp::Identity;
};

constexpr int CeilDiv(int a, int b) { return (a + b - 1) / b; }

constexpr const char* ModeName(KernelMode mode) {
    switch (mode) {
        case KernelMode::Dense:
            return "dense";
        case KernelMode::Masked:
            return "masked";
        case KernelMode::Contiguous:
            return "contiguous";
        case KernelMode::Batch:
            return "batch";
    }
    return "unknown";
}

constexpr bool TileAllowedFor(const TileSpec& t, KernelMode mode) {
    return !t.dense_only || mode == KernelMode::Dense ||
           (t.batch && mode == KernelMode::Batch);
}

constexpr bool TileFitsShape(const TileSpec& t, const GemmShape& s,
                             KernelMode mode) {
    if (IsQuantOp(s.op) && !t.quantizes()) {
        return false;
    }
    if (t.swap_ab && !t.pair()) {
        if (s.m > 2 * t.act_m()) {
            return false;
        }
    } else if (t.act_n() <= 64 && !t.pair() && s.m > 4 * t.act_m()) {
        return false;
    }
    if (t.swap_ab && t.act_m() == 16 && s.m_grid > 16) {
        return false;
    }
    const bool n_ok = (t.act_n() > 128 && t.act_n() % 128 != 0)
                          ? (s.n % 128 == 0 && s.n >= 384)
                          : s.n % (t.act_n() * t.cluster_n) == 0;
    if (!n_ok || s.k % t.block_k != 0) {
        return false;
    }
    if (s.m % t.act_m() == 0 || mode == KernelMode::Batch) {
        return true;
    }
    if (mode == KernelMode::Dense && t.swap_ab && t.pair() &&
        !IsQuantOp(s.op)) {
        return true;
    }
    return !t.pair() && mode == KernelMode::Dense && s.m <= t.act_m();
}

constexpr double WaveFill(const TileSpec& t, const GemmShape& s) {
    const int units = s.sm_count / (t.pair() ? 2 : 1);
    const int grid_tiles =
        CeilDiv(s.m_grid, t.act_m()) * CeilDiv(s.n, t.act_n());
    return units > 0 ? static_cast<double>(grid_tiles) /
                           (CeilDiv(grid_tiles, units) * units)
                     : 0.0;
}

}  // namespace halops
