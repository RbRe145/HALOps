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

#include "kernel/gemm/epilogue.cuh"

namespace halops {

template <typename KernelTraits>
template <class TmemStorage>
CUTLASS_DEVICE void CollectiveEpilogue<KernelTraits>::epilogue_swap(
    Params const& epilogue_params, AccumulatorPipeline& acc_pipeline,
    SharedStorage& shared_storage, TmemStorage& tmem_storage, int warp_idx,
    TileScheduler<KernelTraits>& scheduler) {
    using namespace mxfp8;
    constexpr int kChunk = KernelTraits::KEpiChunk;
    constexpr int kMyChunks = KTileRows / kChunk / KEpilogueWgs;
    constexpr int kRow = KernelTraits::KEpiRowBytes;
    constexpr int kRowVecs = kRow / KVec;
    constexpr int kWarpVecs = kRowVecs / cutlass::NumWarpsPerWarpGroup;
    constexpr int kStores =
        cute::min(kChunk * kRowVecs, int{cutlass::NumThreadsPerWarpGroup});
    constexpr int kVecs = kChunk * kRowVecs / kStores;
    constexpr int kLoads = kChunk / kMatRows;
    constexpr uint32_t kHalfLanes = cutlass::NumThreadsPerHalfWarp
                                    << KTmemLaneShift;
    constexpr int kVals = KQuadRegs / KAccColsPerOut;
    constexpr int kBankRows = cute::max(1, kBankBytes / kRow);
    using SfRow = cute::conditional_t<KGlu, uint16_t, uint32_t>;

    const int wg = warp_idx / cutlass::NumWarpsPerWarpGroup,
              w = warp_idx % cutlass::NumWarpsPerWarpGroup;
    const int lane = cutlass::canonical_lane_idx();
    const int tid = w * cutlass::NumThreadsPerWarp + lane;
    const int cta_v = pair_rank();
    const SituCoef situ = epilogue_params.situ;
    uint8_t* const stage = reinterpret_cast<uint8_t*>(&shared_storage) +
                           KStagedSmem + wg * 2 * KernelTraits::KEpiBufBytes;
    const auto vec_off = [](int r, int v) {
        return r * kRow + (v ^ (r % kMatRows / kBankRows)) * KVec;
    };
    const int st_off =
        vec_off(lane % kMatRows, w * kWarpVecs + lane / kMatRows % kWarpVecs);
    const int ld_row = tid / kRowVecs, ld_vec = tid % kRowVecs;
    const bool storer = tid < kStores;
    PendingStore<kVecs, SfRow> pend{};
    const auto store_pending = [&]() {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kVecs; ++j) {
            if (pend.row_dst[j]) {
                *reinterpret_cast<uint4*>(pend.row_dst[j]) = pend.row[j];
            }
        }
        if (KQuantD && pend.sf_dst) {
            *reinterpret_cast<SfRow*>(pend.sf_dst) = pend.sf;
        }
    };

    int buf_i = 0;
    AccumulatorPipelineState acc_pipe_consumer_state;
    while (scheduler.is_valid()) {
        const uint32_t block_m_idx = scheduler.m_idx() * KNumCTA + cta_v;
        const TileRows rows = tile_rows(scheduler, epilogue_params.m,
                                        block_m_idx, scheduler.n_idx());
        const int col0 =
            block_m_idx * cutlass::NumThreadsPerWarpGroup / KAccColsPerOut;
        const int64_t bcol0 = batch_col0(epilogue_params, scheduler);
        const auto row_off = [&](int64_t r) {
            return d_row(epilogue_params, rows, r) + bcol0;
        };
        const auto in_rows = [&](int64_t r) {
            return r >= (int64_t)rows.lo && r < (int64_t)rows.hi;
        };
        const auto chunk_row = [&](int i) {
            return (int64_t)rows.row0 + (wg + i * KEpilogueWgs) * kChunk;
        };
        float alpha = 1.0f;
        if constexpr (HasAlpha) {
            alpha = shared_storage.alpha[scheduler.expert_idx()];
        }
        uint32_t g[KGateMul ? kMyChunks : 1][kLoads][kQuad];
        if constexpr (KGateMul) {
            const TypeC* base = epilogue_params.ptr_gate + col0 +
                                w * cutlass::NumThreadsPerWarp +
                                kMatRows * (lane % kQuad);
            constexpr int kRound = KGateRound;
            uint32_t dep = 0;
            CUTLASS_PRAGMA_UNROLL
            for (int i0 = 0; i0 < kMyChunks; i0 += kRound) {
                uint4 x[kRound][kLoads];
                CUTLASS_PRAGMA_UNROLL
                for (int i = i0; i < i0 + kRound && i < kMyChunks; ++i) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int l = 0; l < kLoads; ++l) {
                        const int64_t r =
                            chunk_row(i) + l * kMatRows + lane / kQuad;
                        x[i - i0][l] =
                            in_rows(r)
                                ? __ldg(reinterpret_cast<const uint4*>(
                                      base +
                                      gate_row(epilogue_params, rows, r) +
                                      bcol0 + dep))
                                : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                dep = __shfl_sync(~0u, x[0][0].x, lane) ^ x[0][0].x;
                CUTLASS_PRAGMA_UNROLL
                for (int i = i0; i < i0 + kRound && i < kMyChunks; ++i) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int l = 0; l < kLoads; ++l) {
                        quad_transpose_4x4(x[i - i0][l], lane, g[i][l]);
                        for (uint32_t& e : g[i][l]) gate_act(e);
                    }
                }
            }
        }
        float glu_bias[2 * kVals] = {};
        if (KGlu && epilogue_params.ptr_c) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < 2 * kVals; ++j) {
                glu_bias[j] = static_cast<float>(
                    epilogue_params
                        .ptr_c[block_m_idx * cutlass::NumThreadsPerWarpGroup +
                               w * cutlass::NumThreadsPerWarp + lane / kQuad +
                               kMatRows * j]);
            }
        }
        uint8_t* const dst0 =
            reinterpret_cast<uint8_t*>(epilogue_params.ptr_d) +
            (row_off(chunk_row(0) + ld_row) + col0) * sizeof(TypeD) +
            ld_vec * KVec;
        const int64_t chunk_stride =
            KEpilogueWgs * kChunk * epilogue_params.d_ld * sizeof(TypeD);
        const int64_t vec_stride =
            kStores / kRowVecs * epilogue_params.d_ld * sizeof(TypeD);
        uint32_t row_ok = 0;
        int sf_off[kMyChunks];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kMyChunks; ++i) {
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kVecs; ++j) {
                const int64_t r =
                    chunk_row(i) + ld_row + j * (kStores / kRowVecs);
                if (storer && in_rows(r)) row_ok |= 1u << (i * kVecs + j);
            }
            sf_off[i] = KQuantD && tid < kChunk && in_rows(chunk_row(i) + tid)
                            ? (int)sf_offset(epilogue_params, rows,
                                             chunk_row(i) + tid, bcol0 + col0)
                            : -1;
        }
        acc_pipeline.consumer_wait(acc_pipe_consumer_state);
        const uint32_t acc =
            cute::raw_pointer_cast(
                tmem_storage
                    .tmem_accumulators(cute::_, cute::_, cute::_,
                                       acc_pipe_consumer_state.index())
                    .data()) +
            ((uint32_t)(w * cutlass::NumThreadsPerWarp) << KTmemLaneShift);
        using ChunkRaw = uint32_t[kLoads][2][KQuadRegs];
        using ChunkVals = __nv_bfloat162[kLoads][kVals];
        using ChunkMax = uint32_t[kLoads];
        const auto tmem_load_chunk = [&](int i, ChunkRaw& r) {
            CUTLASS_PRAGMA_UNROLL
            for (int l = 0; l < kLoads; ++l) {
                const uint32_t a =
                    acc + (wg + i * KEpilogueWgs) * kChunk + l * kMatRows;
                cute::SM100_TMEM_LOAD_16dp256b1x::copy(a, r[l][0][0],
                                                       r[l][0][1], r[l][0][2],
                                                       r[l][0][KQuadRegs - 1]);
                cute::SM100_TMEM_LOAD_16dp256b1x::copy(
                    a + kHalfLanes, r[l][1][0], r[l][1][1], r[l][1][2],
                    r[l][1][KQuadRegs - 1]);
            }
        };
        const auto to_vals = [&](int i, const ChunkRaw& r, ChunkVals& v) {
            CUTLASS_PRAGMA_UNROLL
            for (int l = 0; l < kLoads; ++l) {
                const auto acc2 = [&](int j) {
                    const float2 x = make_float2(
                        __uint_as_float(r[l][j / 2][2 * (j % 2)]) * alpha,
                        __uint_as_float(r[l][j / 2][2 * (j % 2) + 1]) * alpha);
                    if constexpr (KGlu) {
                        return __fadd2_rn(
                            x, make_float2(glu_bias[j], glu_bias[j]));
                    } else {
                        return x;
                    }
                };
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < kVals; ++j) {
                    if constexpr (KGlu) {
                        v[l][j] = __float22bfloat162_rn(
                            situ_glu(acc2(j), acc2(j + kVals), situ.inv_beta,
                                     situ.gate_up_scale, situ.inv_linear_beta));
                    } else {
                        const float2 x = acc2(j);
                        v[l][j] = __floats2bfloat162_rn(act(x.x), act(x.y));
                    }
                    if constexpr (KGateMul) {
                        uint32_t t;
                        cute::SM75_U32x1_MOVM_T::copy(g[i][l][j], t);
                        v[l][j] =
                            __hmul2(v[l][j],
                                    reinterpret_cast<const __nv_bfloat162&>(t));
                    }
                }
            }
        };
        const auto amax_buf = [&](int b) {
            return reinterpret_cast<uint32_t*>(
                stage + b * KernelTraits::KEpiBufBytes +
                kChunk * (kRow + KernelTraits::KSwapSfRowBytes));
        };
        const auto row_scales = [&](const ChunkVals& v, ChunkMax& m, int b) {
            CUTLASS_PRAGMA_UNROLL
            for (int l = 0; l < kLoads; ++l) {
                m[l] = exp8_pair(abs_max<kVals>(v[l]));
            }
            CUTLASS_PRAGMA_UNROLL
            for (int x = kQuad; x < cutlass::NumThreadsPerWarp; x <<= 1) {
                CUTLASS_PRAGMA_UNROLL
                for (int l = 0; l < kLoads; ++l) {
                    m[l] = __vmaxu2(m[l], __shfl_xor_sync(~0u, m[l], x));
                }
            }
            if (KGlu && lane < kQuad) {
                CUTLASS_PRAGMA_UNROLL
                for (int l = 0; l < kLoads; ++l) {
                    amax_buf(b)[(w * kLoads + l) * kQuad + lane] = m[l];
                }
            }
        };
        const auto stage_chunk = [&](int i, const ChunkVals& v, ChunkMax& m) {
            uint8_t* const buf = stage + buf_i * KernelTraits::KEpiBufBytes;
            uint8_t* const sf_buf = buf + kChunk * kRow;
            CUTLASS_PRAGMA_UNROLL
            for (int l = 0; l < kLoads; ++l) {
                if constexpr (KGlu) {
                    m[l] = __vmaxu2(
                        m[l], amax_buf(buf_i)[((w ^ 1) * kLoads + l) * kQuad +
                                              lane % kQuad]);
                }
                auto& dst = *reinterpret_cast<cute::uint128_t*>(
                    buf + st_off + l * kMatRows * kRow);
                if constexpr (KQuantD) {
                    const uint32_t e_lo = scale_of_exp8(m[l] & KLowHalfMask);
                    const uint32_t e_hi = scale_of_exp8(m[l] >> KHalfBits);
                    const uint32_t sc_bits = multiplier_bits(e_lo) |
                                             multiplier_bits(e_hi) << KHalfBits;
                    const __nv_bfloat162 sc =
                        reinterpret_cast<const __nv_bfloat162&>(sc_bits);
                    if constexpr (KGlu) {
                        cute::SM100_U8x4_STSM_T::copy(
                            e4m3x4(v[l][0], v[l][1], sc), dst);
                    } else {
                        cute::SM100_U8x8_STSM_T::copy(
                            e4m3x4(v[l][0], v[l][1], sc),
                            e4m3x4(v[l][2], v[l][KQuadRegs - 1], sc), dst);
                    }
                    if (lane < kMatRows && w % KAccColsPerOut == 0) {
                        sf_buf[(l * kMatRows + 2 * (lane % kQuad) +
                                lane / kQuad) *
                                   sizeof(SfRow) +
                               w / KAccColsPerOut] =
                            (uint8_t)(lane < kQuad ? e_lo : e_hi);
                    }
                } else {
                    const auto& u =
                        reinterpret_cast<const uint32_t(&)[KQuadRegs]>(v[l]);
                    cute::SM90_U16x8_STSM_T::copy(u[0], u[1], u[2],
                                                  u[KQuadRegs - 1], dst);
                }
            }
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup,
                                              KEpiBarrier + wg);
            store_pending();
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < kVecs; ++j) {
                const int r = ld_row + j * (kStores / kRowVecs);
                pend.row[j] = *reinterpret_cast<const uint4*>(
                    buf + vec_off(r % kChunk, ld_vec));
                pend.row_dst[j] = row_ok >> (i * kVecs + j) & 1u
                                      ? dst0 + i * chunk_stride + j * vec_stride
                                      : nullptr;
            }
            if constexpr (KQuantD) {
                pend.sf = *reinterpret_cast<const SfRow*>(
                    sf_buf + (tid % kChunk) * sizeof(SfRow));
                pend.sf_dst = sf_off[i] >= 0
                                  ? epilogue_params.ptr_sfd + sf_off[i]
                                  : nullptr;
            }
            buf_i ^= 1;
        };
        ChunkRaw raw[2];
        ChunkVals cv[2];
        ChunkMax cm[2];
        tmem_load_chunk(0, raw[0]);
        if (kMyChunks > 1) tmem_load_chunk(1, raw[1]);
        cutlass::arch::fence_view_async_tmem_load();
        if (kMyChunks <= 2) {
            acc_pipeline.consumer_release(acc_pipe_consumer_state);
        }
        to_vals(0, raw[0], cv[0]);
        if constexpr (KQuantD) row_scales(cv[0], cm[0], buf_i);
        if constexpr (KGlu) {
            cutlass::arch::NamedBarrier::sync(cutlass::NumThreadsPerWarpGroup,
                                              KEpiBarrier + wg);
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kMyChunks; ++i) {
            if (i + 1 < kMyChunks) {
                to_vals(i + 1, raw[(i + 1) % 2], cv[(i + 1) % 2]);
                if (i + 2 < kMyChunks) tmem_load_chunk(i + 2, raw[i % 2]);
                if constexpr (KQuantD) {
                    row_scales(cv[(i + 1) % 2], cm[(i + 1) % 2], buf_i ^ 1);
                }
            }
            stage_chunk(i, cv[i % 2], cm[i % 2]);
            if (i + 2 < kMyChunks) {
                cutlass::arch::fence_view_async_tmem_load();
                if (i + KAccReleaseAhead == kMyChunks) {
                    acc_pipeline.consumer_release(acc_pipe_consumer_state);
                }
            }
        }
        store_pending();
        pend = {};
        ++acc_pipe_consumer_state;
        scheduler.advance();
    }
}

}  // namespace halops
