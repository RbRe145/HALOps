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

#include <cuda_runtime.h>

#include <cstdint>

namespace halops {

struct PrefillPermuteCfg {
    static constexpr int kBlockThreads = 256;
    static constexpr int kMinBlocksPerSm = 5;
    static constexpr uintptr_t kAlignment = 128;
    static constexpr int kVecBytes = sizeof(uint4);
    static constexpr int kTileTokens = 128;
    static constexpr int kLaneGroup = 32;
    static constexpr int kSfCols = 4;
    static constexpr int kSfWordBytes = sizeof(uint32_t);
    static constexpr int kSfAtomBytes = kTileTokens * kSfCols;
    static constexpr int kSfBlockShift = 11;
    static constexpr uint32_t kByteReplicate = 0x01010101u;
};

}  // namespace halops
