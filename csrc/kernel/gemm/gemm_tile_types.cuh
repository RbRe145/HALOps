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

#include <bit>
#include <cstdint>

#include "common/mx_quant.cuh"
#include "kernel/gemm/utils.cuh"

namespace halops {

struct GemmEpiTuning {
    static constexpr int kSwapEpiChunk = 2 * kMatRows;
    static constexpr int kSfbRowShiftAlign = 64;
};

template <int BM, int BN, int BK, int PST, int EST, int CM = 1, int CN = 1,
          int OVLP = 0, int REG = 208, bool SWZ = false, bool FENCE = false,
          bool SWAP = false, bool FP4 = false, int SFVS = 16,
          bool ALPHA = false, bool BIAS = false,
          KernelMode MODE = KernelMode::Dense,
          EpilogueOp OP = EpilogueOp::Identity>
struct GemmTile : GemmKernelConfig {
    static constexpr int KBlockM = BM;
    static constexpr int KBlockN = BN;
    static constexpr int KBlockK = BK;
    static constexpr int KPrologueStages = PST;
    static constexpr int KEpilogueStages = EST;
    static constexpr int KClusterM = CM;
    static constexpr int KClusterN = CN;
    static constexpr int KTmemOverlapCols = OVLP;
    static constexpr int KNumRegsEpilogue = REG;
    static constexpr bool SkipTmemFence = FENCE;
    static constexpr bool UseTileSwizzle = SWZ;
    static constexpr bool SwapAB = SWAP;
    static constexpr bool KIsFP4 = FP4;
    static constexpr int KSfVecSize = SFVS;
    static constexpr bool HasAlpha = ALPHA;
    static constexpr bool AddBias = BIAS;
    static constexpr KernelMode KernelType = MODE;
    static constexpr bool IsPairUmma = (CM * CN) > 1;
    static constexpr EpilogueOp KEpiOp = OP;
    static constexpr bool KSwapSfbRun = SWAP;
};

struct TileSpec {
    int block_m = 0;
    int block_n = 0;
    int block_k = 0;
    int main_stages = 2;
    int epi_stages = 2;
    int cluster_m = 1;
    int cluster_n = 1;
    int tmem_overlap = 0;
    int epi_regs = 208;
    bool swap_ab = false;
    bool skip_fence = false;
    bool swizzle = false;
    bool bias = false;

    bool dense_only = false;
    bool batch = false;
    bool searchable = true;
    int quant_stages = 0;

    constexpr bool pair() const { return cluster_m * cluster_n > 1; }
    constexpr int act_m() const { return swap_ab ? block_n : block_m; }
    constexpr int act_n() const { return swap_ab ? block_m : block_n; }
    constexpr bool quantizes() const {
        return !bias &&
               (swap_ab
                    ? block_n % GemmEpiTuning::kSwapEpiChunk == 0
                    : block_n % (2 * mxfp8::kGroup) == 0 &&
                          std::has_single_bit(static_cast<unsigned>(block_n)));
    }
    constexpr int stages_for(EpilogueOp op) const {
        return IsQuantOp(op) && quant_stages ? quant_stages : main_stages;
    }

    friend constexpr bool operator==(const TileSpec&,
                                     const TileSpec&) = default;
};

enum class MmaKind : int32_t {
    BF16 = 0,
    MXFP8 = 1,
    MXFP4 = 2,
    NVFP4 = 3,
    MXFP8FP4 = 4,
};

template <MmaKind Kind>
struct MmaTraits;

template <>
struct MmaTraits<MmaKind::MXFP8> {
    using Operand = cutlass::float_e4m3_t;
    using OperandA = Operand;
    using OperandB = Operand;
    using Output = cutlass::bfloat16_t;
    using Scale = cutlass::float_ue8m0_t;
    static constexpr bool kFp4 = false;
    static constexpr int kSfVecSize = 16;
    static constexpr bool kHasAlpha = false;
    static constexpr const char* kName = "w8a8-mxfp8";
};

template <>
struct MmaTraits<MmaKind::NVFP4> {
    using Operand = cutlass::float_e2m1_t;
    using OperandA = Operand;
    using OperandB = Operand;
    using Output = cutlass::bfloat16_t;
    using Scale = cutlass::float_ue4m3_t;
    static constexpr bool kFp4 = true;
    static constexpr int kSfVecSize = 16;
    static constexpr bool kHasAlpha = true;
    static constexpr const char* kName = "w4a4-nvfp4";
};

template <>
struct MmaTraits<MmaKind::MXFP4> {
    using Operand = cutlass::float_e2m1_t;
    using OperandA = Operand;
    using OperandB = Operand;
    using Output = cutlass::bfloat16_t;
    using Scale = cutlass::float_ue8m0_t;
    static constexpr bool kFp4 = true;
    static constexpr int kSfVecSize = 32;
    static constexpr bool kHasAlpha = false;
    static constexpr const char* kName = "w4a4-mxfp4";
};

template <>
struct MmaTraits<MmaKind::MXFP8FP4> {
    using Operand = cutlass::float_e2m1_t;
    using OperandA = cutlass::float_e4m3_t;
    using OperandB = cutlass::float_e2m1_t;
    using Output = cutlass::bfloat16_t;
    using Scale = cutlass::float_ue8m0_t;
    static constexpr bool kFp4 = false;
    static constexpr int kSfVecSize = 32;
    static constexpr bool kHasAlpha = false;
    static constexpr const char* kName = "w4a8-mxfp4";
};

template <MmaKind Kind, KernelMode Mode, TileSpec S,
          EpilogueOp Op = EpilogueOp::Identity>
using MakeTile =
    GemmTile<S.block_m, S.block_n, S.block_k, S.stages_for(Op), S.epi_stages,
             S.cluster_m, S.cluster_n, S.tmem_overlap, S.epi_regs, S.swizzle,
             S.skip_fence, S.swap_ab, MmaTraits<Kind>::kFp4,
             MmaTraits<Kind>::kSfVecSize, MmaTraits<Kind>::kHasAlpha, S.bias,
             Mode, Op>;

}  // namespace halops
