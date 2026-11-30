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
#include <cutlass/fast_math.h>

#include <numeric>

#include "kernel/gemm/kernel_traits.cuh"

namespace halops {

// Persistent tile scheduler: clusters stride over a global tile space ordered
// expert by expert (non-Masked modes form a single logical expert).
// With UseTileSwizzle tiles are visited in S x S blocks, otherwise linearly
// (S = 1), where the tile space holds only valid (masked_m) tiles.
template <typename KernelTraits>
struct TileScheduler {
    using TiledMma = typename KernelTraits::TiledMma;
    using TiledMma_SF = typename KernelTraits::TiledMma_SF;
    using TileShape = typename KernelTraits::TileShape;
    using ClusterShape_MNK = typename KernelTraits::ClusterShape_MNK;

    using ClusterLayout_VMNK = decltype(cute::tiled_divide(
        cute::make_layout(ClusterShape_MNK{}),
        cute::make_tile(typename TiledMma::AtomThrID{})));

    static constexpr int kClusterMTiles = cute::size<1>(ClusterLayout_VMNK{});
    static constexpr int kClusterNTiles = cute::size<2>(ClusterLayout_VMNK{});
    static constexpr bool SwapAB = KernelTraits::SwapAB;
    static constexpr bool UseTileSwizzle = KernelTraits::UseTileSwizzle;
    static constexpr bool KDenseW8A8MXFP8 = KernelTraits::KDenseW8A8MXFP8;
    static constexpr bool IsBatch =
        KernelTraits::KernelType == KernelMode::Batch;
    static_assert(!IsBatch || !UseTileSwizzle,
                  "Batch tiles straddling two batches need the compact order");
    static constexpr int kExpertTileSize =
        SwapAB ? cute::size<1>(TileShape{}) : cute::size<0>(TileShape{});
    static constexpr int kExpertClusterTiles =
        SwapAB ? kClusterNTiles : kClusterMTiles;
    static constexpr int kExpertClusterRows =
        kExpertTileSize * kExpertClusterTiles;
    static constexpr int kBatchSearchSteps = 3;

    struct Params {
        int m;
        int n;
        int num_experts;
        int max_m_per_expert;
        int const* masked_m;
        int const* expert_ids;
        int swizzle_size;
        int expert_ctm;
        int expert_ctn;
        int total_tiles;
        cutlass::FastDivmod divmod_tiles;
        cutlass::FastDivmod divmod_ss;
        cutlass::FastDivmod divmod_blocks;
        cutlass::FastDivmod divmod_s;

        bool use_compact_sched;
        int batch_own_tiles;
        cutlass::FastDivmod divmod_batch_period;
        cutlass::FastDivmod divmod_slow_tiles;
        cutlass::FastDivmod divmod_own_tiles;
        int batch_valid_tiles;
        float batch_per_tile;
    };

    static Params to_underlying_arguments(int m, int n, int num_experts = 0,
                                          int max_m_per_expert = 0,
                                          int const* masked_m = nullptr,
                                          int const* expert_ids = nullptr);

    uint32_t tile_num_m_;
    uint32_t tile_num_n_;
    uint32_t cluster_m_tiles_;
    uint32_t cluster_n_tiles_;
    uint32_t cta_m_offset_;
    uint32_t cta_n_offset_;
    uint32_t cta_v_;

    uint32_t cluster_num_;
    uint32_t current_tile_id_;

    uint32_t expert_ctm_;
    uint32_t expert_ctn_;
    uint32_t total_tiles_;
    cutlass::FastDivmod divmod_tiles_;
    cutlass::FastDivmod divmod_ss_;
    cutlass::FastDivmod divmod_blocks_;
    cutlass::FastDivmod divmod_s_;

    uint32_t num_experts_;
    uint32_t max_m_per_expert_;
    int const* masked_m_;
    int const* expert_ids_;

    bool use_compact_sched_;
    uint32_t batch_own_tiles_;
    cutlass::FastDivmod divmod_batch_period_;
    cutlass::FastDivmod divmod_slow_tiles_;
    cutlass::FastDivmod divmod_own_tiles_;
    uint32_t batch_valid_tiles_;
    float batch_per_tile_;
    uint32_t act_row0_;
    uint32_t total_valid_tiles_;
    uint32_t cached_expert_;
    uint32_t cached_expert_start_;
    uint32_t cached_expert_end_;

    uint32_t m_idx_;
    uint32_t n_idx_;
    uint32_t expert_idx_;
    bool is_valid_;

    CUTLASS_DEVICE uint32_t batch_first_cluster_tile(uint32_t e) const {
        if (batch_own_tiles_) return e * batch_own_tiles_;
        return e * max_m_per_expert_ / kExpertClusterRows;
    }
    CUTLASS_DEVICE uint32_t batch_cluster_tiles(uint32_t e) const {
        if (batch_own_tiles_) return batch_own_tiles_;
        return ((e + 1) * max_m_per_expert_ - 1) / kExpertClusterRows -
               batch_first_cluster_tile(e) + 1;
    }

    CUTLASS_DEVICE uint32_t batch_tiles_before(uint32_t e) const {
        if (batch_own_tiles_) return e * batch_own_tiles_;
        return batch_first_cluster_tile(e) + e -
               divmod_batch_period_.div(static_cast<int>(e));
    }

    CUTLASS_DEVICE uint32_t expert_first_cluster_tile(uint32_t e) const {
        if constexpr (IsBatch) {
            return batch_first_cluster_tile(e);
        } else {
            return e * (SwapAB ? expert_ctn_ : expert_ctm_);
        }
    }

    CUTLASS_DEVICE uint32_t expert_slow_tiles() const {
        return SwapAB ? expert_ctm_ : expert_ctn_;
    }

    CUTLASS_DEVICE uint32_t expert_valid_tiles(uint32_t e) const;

    CUTLASS_DEVICE
    TileScheduler(Params const& params);

    CUTLASS_DEVICE int cta_v() const { return cta_v_; }
    CUTLASS_DEVICE bool is_valid() const { return is_valid_; }
    CUTLASS_DEVICE uint32_t m_idx() const { return m_idx_; }
    CUTLASS_DEVICE uint32_t n_idx() const { return n_idx_; }
    CUTLASS_DEVICE uint32_t expert_idx() const { return expert_idx_; }
    CUTLASS_DEVICE uint32_t act_row0() const { return act_row0_; }
    CUTLASS_DEVICE uint32_t max_m_per_expert() const {
        return max_m_per_expert_;
    }

    CUTLASS_DEVICE void advance() {
        current_tile_id_ += cluster_num_;
        find_next_valid_tile();
    }

  private:
    // Map a compact tile_id to (cluster_m, cluster_n, expert).
    CUTLASS_DEVICE bool tile_id_to_coords_compact(uint32_t tile_id,
                                                  uint32_t& cluster_m,
                                                  uint32_t& cluster_n,
                                                  uint32_t& expert);

    // Map a global tile_id to (cluster_m, cluster_n, expert).
    CUTLASS_DEVICE bool tile_id_to_coords(uint32_t tile_id, uint32_t& cluster_m,
                                          uint32_t& cluster_n,
                                          uint32_t& expert) const;

    // Scan forward from current_tile_id_ to the next valid tile.
    CUTLASS_DEVICE void find_next_valid_tile();
};

}  // namespace halops
