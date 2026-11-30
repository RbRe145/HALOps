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

#include <algorithm>
#include <numeric>

#include "common/sm100_arch.cuh"
#include "kernel/gemm/gemm_shape.cuh"
#include "kernel/gemm/gemm_tile.cuh"
#include "kernel/gemm/gemm_tile_overrides.cuh"
#include "kernel/gemm/gemm_tuned_dense_fp8.cuh"
#include "kernel/gemm/gemm_utils.h"

namespace halops {

struct CostPlan {
    struct Params {
        double weight;
        double pair_stage;
        double act_n224;
    };
    static constexpr Params kDefault = {
        .weight = 40.0, .pair_stage = 0.0, .act_n224 = 1.01};
    static constexpr Params kDenseFp8 = {
        .weight = 750.0, .pair_stage = 3.25e6, .act_n224 = 1.08};
    static constexpr double kStage = 5.0e5;
    static constexpr double kPairFill = 5.5e6;
    static constexpr double kOverlap = 1.05;
    static constexpr double kSwapPair = 1.03;
    static constexpr double kTieBand = 3e-3;
    static constexpr double kQuantTail = 0.3;
    static constexpr double kQuantRowShift = 1.01;
    static constexpr int kMFloorFp8 = 128;
};

// Activation tiles a launch runs: Batch runs a tile straddling two batches
// once per batch.
inline int ActTiles(const GemmShape& s, const TileSpec& t, KernelMode mode) {
    const int act_m = t.act_m();
    if (mode != KernelMode::Batch || s.m % act_m == 0) {
        return CeilDiv(s.m_grid, act_m);
    }
    if (t.swap_ab && t.pair()) {
        const int align = std::gcd(act_m, kSfAtomM);
        return s.m_grid / s.m *
               CeilDiv(s.m + align - std::gcd(s.m, align), act_m);
    }
    int tiles = 0;
    for (int b = 0; b < s.m_grid / s.m; ++b) {
        tiles += ((b + 1) * s.m - 1) / act_m - b * s.m / act_m + 1;
    }
    return tiles;
}

// PickByCostModel: the heuristic.
inline int PickByCostModel(const TileSpec* tiles, int count, MmaKind kind,
                           const GemmShape& s, KernelMode mode) {
    const bool dense_fp8 = mode == KernelMode::Dense && kind == MmaKind::MXFP8;
    const CostPlan::Params& p =
        dense_fp8 ? CostPlan::kDenseFp8 : CostPlan::kDefault;
    GemmShape floored = s;
    if (dense_fp8) {
        floored.m = std::max(floored.m, CostPlan::kMFloorFp8);
        floored.m_grid = floored.m;
    }
    int best = -1;
    double best_cost = 0.0;
    double best_area = 0.0;
    int best_ctas = 0;
    for (int i = 0; i < count; ++i) {
        const TileSpec& t = tiles[i];
        const GemmShape& c = t.swap_ab && !t.pair() ? s : floored;
        if (t.bias || !t.searchable || !TileAllowedFor(t, mode) ||
            !TileFitsShape(t, c, mode)) {
            continue;
        }
        const int ctas = t.pair() ? 2 : 1;
        const int units = c.sm_count / ctas;
        if (units <= 0) {
            continue;
        }
        const int grid_tiles = ActTiles(c, t, mode) * CeilDiv(c.n, t.act_n());
        const int waves = CeilDiv(grid_tiles, units);
        const double area = static_cast<double>(t.act_m() / ctas) * t.act_n();
        const double weight_bytes = static_cast<double>(t.act_n()) * c.k / ctas;
        const double stages = static_cast<double>(c.k / t.block_k);
        const double tile_cost =
            area * c.k + weight_bytes * p.weight + stages * CostPlan::kStage +
            (ctas == 2 ? CostPlan::kPairFill + stages * p.pair_stage : 0.0);
        const double pair_eff = (ctas == 2 && waves > 1) ? 0.95 : 1.0;
        double total = waves * tile_cost * pair_eff *
                       (t.tmem_overlap ? CostPlan::kOverlap : 1.0) *
                       (t.act_n() == 224 ? p.act_n224 : 1.0) *
                       (t.swap_ab && t.pair() ? CostPlan::kSwapPair : 1.0);
        if (IsQuantOp(s.op)) {
            total += CostPlan::kQuantTail * area * c.k;
            if (t.swap_ab && t.pair() &&
                t.act_m() % GemmEpiTuning::kSfbRowShiftAlign != 0) {
                total *= CostPlan::kQuantRowShift;
            }
        }
        const bool better =
            best < 0 || total < best_cost * (1.0 - CostPlan::kTieBand) ||
            (total <= best_cost * (1.0 + CostPlan::kTieBand) &&
             (area > best_area || (area == best_area && ctas > best_ctas)));
        if (better) {
            best = i;
            best_cost = total;
            best_area = area;
            best_ctas = ctas;
        }
    }
    return best;
}

inline int TileIndex(const TileSpec* tiles, int count, const TileSpec& t) {
    for (int i = 0; i < count; ++i) {
        if (tiles[i] == t) {
            return i;
        }
    }
    return -1;
}

inline const TileSpec* TunedTile(MmaKind kind, KernelMode mode,
                                 const GemmShape& s) {
    if (mode != KernelMode::Dense || kind != MmaKind::MXFP8 ||
        IsQuantOp(s.op)) {
        return nullptr;
    }
    for (const TunedShape& e : DenseFp8TunedPlan::kShapes) {
        if (e.n != s.n || e.k != s.k) {
            continue;
        }
        for (const TunedRow& r : e.rows) {
            if (r.m == s.m) {
                return WaveFill(r.alt, s) > WaveFill(r.tile, s) ? &r.alt
                                                                : &r.tile;
            }
        }
    }
    return nullptr;
}

inline int PickTile(const TileSpec* tiles, int count, MmaKind kind,
                    const GemmShape& s, KernelMode mode) {
    if (s.has_bias) {
        for (int i = 0; i < count; ++i) {
            if (tiles[i].bias) {
                const bool ok = TileAllowedFor(tiles[i], mode) &&
                                TileFitsShape(tiles[i], s, mode);
                return ok ? i : -1;
            }
        }
        return -1;
    }
    for (const TileOverride& r : Overrides(kind, mode)) {
        if (!r.matches(s) || !TileAllowedFor(r.tile, mode) ||
            !TileFitsShape(r.tile, s, mode)) {
            continue;
        }

        return TileIndex(tiles, count, r.tile);
    }
    if (const TileSpec* t = TunedTile(kind, mode, s);
        t && TileAllowedFor(*t, mode) && TileFitsShape(*t, s, mode)) {
        return TileIndex(tiles, count, *t);
    }
    return PickByCostModel(tiles, count, kind, s, mode);
}

}  // namespace halops
