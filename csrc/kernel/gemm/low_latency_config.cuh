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

#include <cuda.h>
#include <cuda_runtime.h>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/barrier.h>
#include <torch/extension.h>

#include <cstdint>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include "common/sm100_arch.cuh"

namespace halops {

struct LlGemmParams {
    const c10::Float8_e4m3fn* __restrict__ ptr_a = nullptr;
    const c10::Float8_e4m3fn* __restrict__ ptr_a2 = nullptr;
    const c10::Float8_e4m3fn* __restrict__ ptr_b = nullptr;
    const c10::Float8_e4m3fn* __restrict__ ptr_b2 = nullptr;
    const uint8_t* __restrict__ ptr_sfa = nullptr;
    const uint8_t* __restrict__ ptr_sfa2 = nullptr;
    const uint8_t* __restrict__ ptr_sfb = nullptr;
    const uint8_t* __restrict__ ptr_sfb2 = nullptr;
    c10::BFloat16* __restrict__ ptr_d = nullptr;
    c10::BFloat16* __restrict__ ptr_d2 = nullptr;
    int n_split = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    int k1 = 0;
    int sfa_stride_mn = 0;
    int sfa2_stride_mn = 0;
    int sfb_stride_mn = 0;
    int sfb2_stride_mn = 0;
    CUtensorMap b_desc = {};
    CUtensorMap b_desc2 = {};
    CUtensorMap a_desc = {};
    CUtensorMap a_desc2 = {};
    CUtensorMap sfb_desc = {};
    CUtensorMap sfb_desc2 = {};
};

struct LlTileSpec {
    int block_n = 0;
    int warps_k = 0;
    int stages = 0;
};

struct LlGemmConfig {
    static constexpr int KMaxM = 16;
    static constexpr int KBPhaseGroups = 2;
    static constexpr int KSfbStages = 4;
    static constexpr int KGroupK = 128;
    static constexpr int KScaleGroupK = 32;
    static constexpr int KScaleGroups = KGroupK / KScaleGroupK;
    static constexpr int KAccStages = 3;
    static constexpr int KMmaN = 8;
    static constexpr int KAtomRows = kSw128AtomRows;
    static constexpr int KRowBytes = kSw128AtomRowBytes;
    static constexpr int KAtomBytes = KAtomRows * KRowBytes;
    static constexpr int KSmemBudgetBytes =
        cutlass::arch::sm100_smem_capacity_bytes;
    static constexpr int KAlignBytes = 16;
    static constexpr int KSfbAlignBytes = 128;
    static constexpr int KASlabAlignBytes = 1024;
    static constexpr uint64_t KTmaCacheHint =
        static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL);
    static constexpr int KRowsTiers[] = {KAtomRows, KMaxM};
    static constexpr int KStageTiers[] = {1, 2, 4, 8};
    static constexpr LlTileSpec KTiles[] = {
        {8, 1},  {8, 2},  {8, 4},  {8, 8},  {8, 16}, {16, 1},
        {16, 2}, {16, 4}, {16, 8}, {32, 1}, {32, 2}, {32, 4},
    };
    static constexpr double KCostIssue = 2.0;
    static constexpr double KCostNarrowTile = 1.15;
    static constexpr double KCostSingleStage = 2.0;
    static constexpr int KWarpShift = 5;
    static constexpr int KQuadShift = 2;
    static constexpr int KQuadMask = 3;
    static constexpr int KChunkBytes = kChunk;
    static constexpr int KRowChunks = KRowBytes / KChunkBytes;
    static constexpr int KWordBytes = 4;
    static constexpr int KScaleChunkWords = 4;
    static constexpr int KAccFrag = 4;
    static constexpr int KFragAWords = 4;
    static constexpr int KFragBWords = 2;
    static constexpr int KOutsWide = 4;
    static constexpr int KByteBits = 8;
    static constexpr uint32_t KByteMask = 0xffu;
    static constexpr int KFloatMantissaBits = 23;
    static constexpr float KSigmoidRescale = 0x1p-64f;
};

using Barrier = cutlass::arch::ClusterTransactionBarrier;

struct LlSmemPlan {
    int sfa_pitch;
    int sfb_pitch;
    int sfb2_pitch;
    int sfb_slot_ints;
    int b_off;
    int sfa_off;
    int sfb_off;
    int bars_off;
    int acc_off;
    int total_bytes;
    int fixed_bytes;
    int per_stage_bytes;
};

__host__ __device__ constexpr int ll_warp_pair(int warps_n) {
    return warps_n * LlGemmConfig::KMmaN % LlGemmConfig::KMaxM == 0
               ? LlGemmConfig::KMaxM / LlGemmConfig::KMmaN
               : 1;
}

template <int BlockN, int WarpsK, int RowsA, int Stages>
struct LlTile : LlGemmConfig {
    static constexpr int KBlockN = BlockN;
    static constexpr int KWarpsN = BlockN / KMmaN;
    static constexpr int KWarpsK = WarpsK;
    static constexpr int KRowsA = RowsA;
    static constexpr int KStages = Stages;
    static constexpr int KAAtoms = RowsA / KAtomRows;
    static constexpr int KPair = ll_warp_pair(KWarpsN);
    static constexpr bool KSwapAB = RowsA == KAtomRows && KPair > 1;
    static constexpr int KOuts = 2 * KAAtoms;
    static constexpr int KATileBytes = KAAtoms * KAtomBytes;
    static constexpr int KBPhaseBytes = KBPhaseGroups * KWarpsN * KAtomBytes;
    static constexpr int KAccCols = KAccStages * KWarpsN;
    static constexpr int KAccSplits = WarpsK * KPair;
    static constexpr int KAccSlot = KAccSplits * kWarp * KOuts;
    static constexpr int KConsumerWarps = KWarpsN * WarpsK;
    static constexpr int KThreads = kWarp * (KConsumerWarps + 1 + KWarpsN);
};

struct LlSmem {
    uint8_t* a_resident;
    uint8_t* b_rings;
    int32_t* sfa_resident;
    int32_t* sfb_ring;
    float* acc_slots;
    Barrier* a_full;
    Barrier* sfa_full;
    Barrier* sfb_full;
    Barrier* sfb_empty;
    Barrier* b_full;
    Barrier* b_empty;
    Barrier* acc_full;
    Barrier* acc_empty;
    int sfa_pitch;
    int sfb_pitch;
    int sfb2_pitch;
    int sfb_slot_ints;
};

}  // namespace halops
