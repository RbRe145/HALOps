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

#include "kernel/gemm/tile_scheduler_decl.cuh"

namespace halops {

template <typename KernelTraits>
CUTLASS_DEVICE uint32_t
TileScheduler<KernelTraits>::expert_valid_tiles(uint32_t e) const {
    int valid_ct;
    if constexpr (IsBatch) {
        valid_ct = batch_cluster_tiles(e);
    } else {
        int valid_m = __ldg(&masked_m_[e]);
        valid_ct = (valid_m + kExpertClusterRows - 1) / kExpertClusterRows;
    }
    if constexpr (SwapAB) {
        return expert_ctm_ * valid_ct;
    } else {
        return valid_ct * expert_ctn_;
    }
}

template <typename KernelTraits>
CUTLASS_DEVICE TileScheduler<KernelTraits>::TileScheduler(Params const& params)
    : num_experts_(params.num_experts),
      max_m_per_expert_(params.max_m_per_expert),
      masked_m_(params.masked_m),
      expert_ids_(params.expert_ids),
      expert_ctm_(params.expert_ctm),
      expert_ctn_(params.expert_ctn),
      total_tiles_(params.total_tiles),
      divmod_tiles_(params.divmod_tiles),
      divmod_ss_(params.divmod_ss),
      divmod_blocks_(params.divmod_blocks),
      divmod_s_(params.divmod_s),
      use_compact_sched_(params.use_compact_sched),
      batch_own_tiles_(params.batch_own_tiles),
      divmod_batch_period_(params.divmod_batch_period),
      divmod_slow_tiles_(params.divmod_slow_tiles),
      divmod_own_tiles_(params.divmod_own_tiles),
      batch_valid_tiles_(params.batch_valid_tiles),
      batch_per_tile_(params.batch_per_tile) {
    tile_num_m_ = cute::ceil_div(params.m, cute::size<0>(TileShape{}));
    tile_num_n_ = cute::ceil_div(params.n, cute::size<1>(TileShape{}));

    cluster_num_ = cute::cluster_grid_dims().x * cute::cluster_grid_dims().y;
    int cluster_idx =
        cute::cluster_id_in_grid().x * cute::cluster_grid_dims().y +
        cute::cluster_id_in_grid().y;

    cute::Layout cluster_layout_vmnk =
        cute::tiled_divide(cute::make_layout(ClusterShape_MNK{}),
                           cute::make_tile(typename TiledMma::AtomThrID{}));
    int block_rank = cute::block_rank_in_cluster();
    auto cta_coord_vmnk = cluster_layout_vmnk.get_flat_coord(block_rank);

    cluster_m_tiles_ = cute::size<1>(cluster_layout_vmnk);
    cluster_n_tiles_ = cute::size<2>(cluster_layout_vmnk);
    cta_m_offset_ = cute::get<1>(cta_coord_vmnk);
    cta_n_offset_ = cute::get<2>(cta_coord_vmnk);
    cta_v_ = cute::get<0>(cta_coord_vmnk);

    if (use_compact_sched_) {
        if constexpr (IsBatch) {
            total_valid_tiles_ = batch_valid_tiles_;
            cached_expert_ = 0;
            cached_expert_start_ = 0;
            cached_expert_end_ = expert_valid_tiles(0);
        } else if constexpr (KernelTraits::KernelType ==
                                 KernelMode::Contiguous ||
                             KernelTraits::KernelType == KernelMode::Dense) {
            total_valid_tiles_ = total_tiles_;
            cached_expert_ = 0;
            cached_expert_start_ = 0;
            cached_expert_end_ = total_tiles_;
        } else {
            total_valid_tiles_ = 0;
            for (uint32_t e = 0; e < num_experts_; e++) {
                total_valid_tiles_ += expert_valid_tiles(e);
            }
            cached_expert_ = 0;
            cached_expert_start_ = 0;
            cached_expert_end_ = expert_valid_tiles(0);
        }
    } else {
        total_valid_tiles_ = 0;
        cached_expert_ = 0;
        cached_expert_start_ = 0;
        cached_expert_end_ = 0;
    }

    current_tile_id_ = cluster_idx;
    find_next_valid_tile();
}

template <typename KernelTraits>
CUTLASS_DEVICE bool TileScheduler<KernelTraits>::tile_id_to_coords_compact(
    uint32_t tile_id, uint32_t& cluster_m, uint32_t& cluster_n,
    uint32_t& expert) {
    if (tile_id >= cached_expert_start_ && tile_id < cached_expert_end_) {
        expert = cached_expert_;
    } else if constexpr (IsBatch) {
        const uint32_t c = divmod_slow_tiles_.div(static_cast<int>(tile_id));
        uint32_t lo;
        if (batch_own_tiles_) {
            lo = divmod_own_tiles_.div(static_cast<int>(c));
        } else {
            lo = min(
                static_cast<uint32_t>(static_cast<float>(c) * batch_per_tile_) +
                    1,
                num_experts_ - 1);
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < kBatchSearchSteps; ++i) {
                if (lo > 0 && batch_tiles_before(lo) > c) --lo;
            }
        }
        expert = lo;
        cached_expert_ = lo;
        cached_expert_start_ = batch_tiles_before(lo) * expert_slow_tiles();
        cached_expert_end_ = cached_expert_start_ + expert_valid_tiles(lo);
    } else {
        uint32_t start = cached_expert_start_;
        uint32_t e = cached_expert_;
        if (tile_id < start) {
            e = 0;
            start = 0;
        }
        while (e < num_experts_) {
            uint32_t tiles_e = expert_valid_tiles(e);
            uint32_t end = start + tiles_e;
            if (tile_id < end) {
                expert = e;
                cached_expert_ = e;
                cached_expert_start_ = start;
                cached_expert_end_ = end;
                break;
            }
            start = end;
            e++;
        }
    }

    int local_tile = static_cast<int>(tile_id - cached_expert_start_);

    int q, r;
    divmod_blocks_.fast_divmod(q, r, local_tile);

    if constexpr (SwapAB) {
        uint32_t local_cluster_m = r;
        uint32_t local_cluster_n = q;
        cluster_m = local_cluster_m;
        cluster_n = expert_first_cluster_tile(expert) + local_cluster_n;
    } else {
        uint32_t local_cluster_m = q;
        uint32_t local_cluster_n = r;
        cluster_m = expert_first_cluster_tile(expert) + local_cluster_m;
        cluster_n = local_cluster_n;
    }
    return true;
}

template <typename KernelTraits>
CUTLASS_DEVICE bool TileScheduler<KernelTraits>::tile_id_to_coords(
    uint32_t tile_id, uint32_t& cluster_m, uint32_t& cluster_n,
    uint32_t& expert) const {
    if constexpr (UseTileSwizzle) {
        int i_expert, i_local_id;
        divmod_tiles_.fast_divmod(i_expert, i_local_id,
                                  static_cast<int>(tile_id));

        int i_block_idx, i_local;
        divmod_ss_.fast_divmod(i_block_idx, i_local, i_local_id);

        int bq, br;
        divmod_blocks_.fast_divmod(bq, br, i_block_idx);

        int lq, lr;
        divmod_s_.fast_divmod(lq, lr, i_local);

        uint32_t block_m = SwapAB ? br : bq;
        uint32_t block_n = SwapAB ? bq : br;
        uint32_t local_m = SwapAB ? lq : lr;
        uint32_t local_n = SwapAB ? lr : lq;

        uint32_t S = divmod_s_.divisor;
        uint32_t expert_m = block_m * S + local_m;
        uint32_t expert_n = block_n * S + local_n;

        if (expert_m >= expert_ctm_ || expert_n >= expert_ctn_) {
            return false;
        }

        expert = i_expert;
        if constexpr (SwapAB) {
            cluster_m = expert_m;
            cluster_n = expert * expert_ctn_ + expert_n;
        } else {
            cluster_m = expert * expert_ctm_ + expert_m;
            cluster_n = expert_n;
        }
    } else {
        int q, r;
        divmod_blocks_.fast_divmod(q, r, static_cast<int>(tile_id));

        if constexpr (SwapAB) {
            cluster_m = r;
            cluster_n = q;
        } else {
            cluster_m = q;
            cluster_n = r;
        }
        expert = 0;
    }
    return true;
}

template <typename KernelTraits>
CUTLASS_DEVICE void TileScheduler<KernelTraits>::find_next_valid_tile() {
    if constexpr (KDenseW8A8MXFP8 && !UseTileSwizzle) {
        while (current_tile_id_ < total_tiles_) {
            int q, r;
            divmod_blocks_.fast_divmod(q, r,
                                       static_cast<int>(current_tile_id_));
            if constexpr (SwapAB) {
                m_idx_ = r * cluster_m_tiles_ + cta_m_offset_;
                n_idx_ = q * cluster_n_tiles_ + cta_n_offset_;
            } else {
                m_idx_ = q * cluster_m_tiles_ + cta_m_offset_;
                n_idx_ = r * cluster_n_tiles_ + cta_n_offset_;
            }
            expert_idx_ = 0;
            is_valid_ = true;
            return;
        }
        is_valid_ = false;
        return;
    }
    if (use_compact_sched_) {
        while (current_tile_id_ < total_valid_tiles_) {
            uint32_t cluster_m, cluster_n, expert;
            uint32_t tile_id = current_tile_id_;
            tile_id_to_coords_compact(tile_id, cluster_m, cluster_n, expert);

            uint32_t m_idx = cluster_m * cluster_m_tiles_ + cta_m_offset_;
            uint32_t n_idx = cluster_n * cluster_n_tiles_ + cta_n_offset_;

            if constexpr (KernelTraits::KernelType == KernelMode::Masked) {
                if constexpr (SwapAB) {
                    uint32_t local_m_cluster = cluster_n - expert * expert_ctn_;
                    uint32_t local_m_start = local_m_cluster *
                                             cluster_n_tiles_ *
                                             cute::size<1>(TileShape{});
                    if (local_m_start >=
                        static_cast<uint32_t>(__ldg(&masked_m_[expert]))) {
                        current_tile_id_ += cluster_num_;
                        continue;
                    }
                } else {
                    uint32_t cluster_m_start = cluster_m * cluster_m_tiles_;
                    if (cluster_m_start * cute::size<0>(TileShape{}) %
                            max_m_per_expert_ >=
                        static_cast<uint32_t>(__ldg(&masked_m_[expert]))) {
                        current_tile_id_ += cluster_num_;
                        continue;
                    }
                }
            }
            m_idx_ = m_idx;
            n_idx_ = n_idx;
            if constexpr (KernelTraits::KActRowTma) {
                constexpr uint32_t kRows = cute::size<1>(TileShape{});
                act_row0_ =
                    batch_own_tiles_
                        ? expert * max_m_per_expert_ /
                                  KernelTraits::KActRowAlign *
                                  KernelTraits::KActRowAlign +
                              (n_idx - batch_first_cluster_tile(expert) *
                                           cluster_n_tiles_) *
                                  kRows
                        : n_idx * kRows;
            }
            if constexpr (KernelTraits::KernelType == KernelMode::Contiguous) {
                if constexpr (SwapAB) {
                    uint32_t global_m_idx = n_idx * cute::size<1>(TileShape{});
                    expert_idx_ = expert_ids_[global_m_idx];
                } else {
                    uint32_t global_m_idx = m_idx * cute::size<0>(TileShape{});
                    expert_idx_ = expert_ids_[global_m_idx];
                }
            } else {
                expert_idx_ = expert;
            }
            is_valid_ = true;
            return;
        }
        is_valid_ = false;
        return;
    }

    while (current_tile_id_ < total_tiles_) {
        uint32_t cluster_m, cluster_n, expert;

        if (!tile_id_to_coords(current_tile_id_, cluster_m, cluster_n,
                               expert)) {
            current_tile_id_ += cluster_num_;
            continue;
        }

        uint32_t m_idx = cluster_m * cluster_m_tiles_ + cta_m_offset_;
        uint32_t n_idx = cluster_n * cluster_n_tiles_ + cta_n_offset_;

        uint32_t m_idx_base = cluster_m * cluster_m_tiles_;
        uint32_t n_idx_base = cluster_n * cluster_n_tiles_;
        if (m_idx_base >= tile_num_m_ || n_idx_base >= tile_num_n_) {
            current_tile_id_ += cluster_num_;
            continue;
        }

        uint32_t expert_idx = 0;

        if constexpr (KernelTraits::KernelType == KernelMode::Masked) {
            if constexpr (SwapAB) {
                expert_idx =
                    n_idx_base * cute::size<1>(TileShape{}) / max_m_per_expert_;
                bool valid = expert_idx < num_experts_ &&
                             n_idx_base * cute::size<1>(TileShape{}) %
                                     max_m_per_expert_ <
                                 __ldg(&masked_m_[expert_idx]);
                if (!valid) {
                    current_tile_id_ += cluster_num_;
                    continue;
                }
            } else {
                expert_idx =
                    m_idx_base * cute::size<0>(TileShape{}) / max_m_per_expert_;
                bool valid = expert_idx < num_experts_ &&
                             m_idx_base * cute::size<0>(TileShape{}) %
                                     max_m_per_expert_ <
                                 __ldg(&masked_m_[expert_idx]);
                if (!valid) {
                    current_tile_id_ += cluster_num_;
                    continue;
                }
            }
        } else if constexpr (KernelTraits::KernelType ==
                             KernelMode::Contiguous) {
            uint32_t global_m_idx = m_idx * cute::size<0>(TileShape{});
            expert_idx = expert_ids_[global_m_idx];
        }

        m_idx_ = m_idx;
        n_idx_ = n_idx;
        expert_idx_ = expert_idx;
        is_valid_ = true;
        return;
    }
    is_valid_ = false;
}

}  // namespace halops
