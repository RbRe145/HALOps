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

#include <c10/util/Float8_e4m3fn.h>
#include <stdint.h>

#include "common/sm100_arch.cuh"

namespace halops {

/// Compile-time configuration of FusedSwigluQuantKernel.
/// kGroupElems_ is 16 (FP4 E2M1, UE4M3 scale) or 32 (FP8 E4M3, UE8M0 scale).
template <typename T, int kGroupElems_>
struct SwigluQuantCfg {
    using InT = T;
    using Fp8 = c10::Float8_e4m3fn;

    static constexpr int kGroupElems = kGroupElems_;
    static constexpr int kFp4GroupElems = 16;
    static constexpr int kGroupsPerTile = 4;
    static constexpr int kTileElems = kGroupsPerTile * kGroupElems;

    static constexpr int kVecBf16 = 8;
    static constexpr int kVecFp8 = 16;
    static constexpr int kVecHalf = 4;

    static constexpr int kWarpShift = 5;
    static constexpr unsigned kFullMask = 0xffffffff;

    static constexpr int kAtomRows = 128;
    static constexpr int kAtomLaneRows = 32;
    static constexpr int kAtomBytes = 512;
    static constexpr int kFp4MnStride = 16;
    static constexpr int kFp4Shift = 4;

    static constexpr float kEpsilon = 1e-10f;
    static constexpr float kFp4Max = 6.f;

    static constexpr int kF32MantBits = 23;
    static constexpr uint32_t kExpMask = 0xFFu;
    static constexpr int kMantMask = 0x007FFFFF;
    static constexpr int kMaxBiasedExp = 254;

    static constexpr int kByte1Shift = 8;
    static constexpr int kByte2Shift = 16;
    static constexpr int kByte3Shift = 24;

    static constexpr int kTilesPerQuad = 4;
    static constexpr int kLanesPerTile = 8;
    static constexpr int kLanesPerTileShift = 3;
    static constexpr int kQuadLane1 = 2;
    static constexpr int kQuadLane2 = 4;
    static constexpr int kQuadLane3 = 6;

    static constexpr int kHalfWarp = 16;
    static constexpr int kPairLane1 = 4;
    static constexpr int kPairLane2 = 8;
    static constexpr int kPairLane3 = 12;

    static constexpr int kTailReduceStart = 4;
    static constexpr int kTailLane1 = 8;
    static constexpr int kTailLane2 = 16;
    static constexpr int kTailLane3 = 24;

    static constexpr int kFp4Sign = 0x8;
    static constexpr float kFp4Bound0 = 0.25f;
    static constexpr float kFp4Bound1 = 0.75f;
    static constexpr float kFp4Bound2 = 1.25f;
    static constexpr float kFp4Bound3 = 1.75f;
    static constexpr float kFp4Bound4 = 2.5f;
    static constexpr float kFp4Bound5 = 3.5f;
    static constexpr float kFp4Bound6 = 5.0f;
    static constexpr int kFp4Mag3 = 3;
    static constexpr int kFp4Mag4 = 4;
    static constexpr int kFp4Mag5 = 5;
    static constexpr int kFp4Mag6 = 6;
    static constexpr int kFp4Mag7 = 7;
};

/// Host launch heuristics of FusedSwigluQuant.
struct SwigluQuantPlan {
    static constexpr int kBlocksPerSm = 4;
};

}  // namespace halops
