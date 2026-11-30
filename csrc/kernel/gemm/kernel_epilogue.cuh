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
CUTLASS_DEVICE void CollectiveEpilogue<KernelTraits>::epilogue(
    Params const& epilogue_params, AccumulatorPipeline& acc_pipeline,
    BiasPipeline& bias_pipeline, SharedStorage& shared_storage,
    TmemStorage& tmem_storage, int warp_idx,
    TileScheduler<KernelTraits>& scheduler) {
    if constexpr (KernelTraits::KSwapStaged) {
        epilogue_swap(epilogue_params, acc_pipeline, shared_storage,
                      tmem_storage, warp_idx, scheduler);
    } else {
        using namespace mxfp8;
        constexpr int kCols = KernelTraits::KEpiComputeN;
        constexpr int kSubN = KernelTraits::KSubTileN;
        constexpr int kU = KQuantD ? kGroup : kSubN;
        constexpr int kUnits = kCols / kU;
        constexpr int kOvlpUnits =
            cute::ceil_div(KernelTraits::KTmemOverlapCols, kU);
        using UnitLoad =
            cute::conditional_t<KQuantD, cute::SM100_TMEM_LOAD_32dp32b32x,
                                CopyOpT2R_Sub>;
        constexpr int kGroups = KQuantD ? kCols / kGroup / KAccColsPerOut : 1;
        using SfWord = cute::conditional_t<
            kGroups == KSfGroupsPerWord, uint32_t,
            cute::conditional_t<kGroups == 2, uint16_t, uint8_t>>;

        const int wg = warp_idx / cutlass::NumWarpsPerWarpGroup;
        const int cta_v = pair_rank();
        const int tx = threadIdx.x % cutlass::NumThreadsPerWarpGroup;
        const size_t out_m = epilogue_params.m;
        const size_t out_n = epilogue_params.n;
        const int64_t d_ld = epilogue_params.d_ld;
        const SituCoef situ = epilogue_params.situ;

        cute::Tensor acc_sub_tile = cute::flat_divide(
            tmem_storage.tmem_accumulators(cute::make_coord(cute::_, cute::_),
                                           cute::_0{}, cute::_0{}, cute::_),
            OverlapComputeTile{});
        cute::TiledCopy tiled_t2r_sub = cute::make_tmem_copy(
            CopyOpT2R_Sub{},
            acc_sub_tile(cute::_, cute::_, cute::_0{}, cute::_0{}, cute::_0{}));
        cute::Tensor thr_rd_sub = cute::make_tensor<TypeD>(
            cute::shape(tiled_t2r_sub.get_slice(tx).partition_D(acc_sub_tile(
                cute::_, cute::_, cute::_0{}, cute::_0{}, cute::_0{}))));
        constexpr int kN = decltype(cute::size(thr_rd_sub))::value;
        const auto shape_d = SwapAB ? cute::make_shape(out_n, out_m, 1)
                                    : cute::make_shape(out_m, out_n, 1);
        cute::Tensor mD = cute::make_tensor(
            cute::make_gmem_ptr(epilogue_params.ptr_d),
            cute::make_layout(
                shape_d,
                cute::conditional_return<SwapAB>(
                    cute::make_stride(cute::Int<1>{}, d_ld, cute::_0{}),
                    cute::make_stride(d_ld, cute::Int<1>{}, cute::_0{}))));
        const auto sub_tiles = [&](auto t) {
            return cute::flat_divide(
                cute::local_tile(
                    t, cute::take<0, 2>(CtaShape_MNK{}),
                    cute::make_coord(cute::_, cute::_, cute::Int<0>{})),
                OverlapComputeTile{});
        };
        using StoreAtom =
            cute::conditional_t<SwapAB || KQuantD, cute::UniversalCopy<TypeD>,
                                cute::SM100_STORE_256bit_CACHE_NOALLOCATION>;
        auto tiled_r2g = cute::make_tiled_copy_D(
            cute::Copy_Atom<StoreAtom, TypeD>{}, tiled_t2r_sub);
        auto thr_r2g = tiled_r2g.get_slice(tx);
        cute::Tensor src_sub = thr_r2g.retile_S(thr_rd_sub);
        cute::Tensor dst_sub = thr_r2g.partition_D(sub_tiles(mD));
        auto dst_coords_sub =
            thr_r2g.partition_D(sub_tiles(cute::make_identity_tensor(shape_d)));
        auto tiled_s2r_bias = cute::make_tiled_copy_D(
            cute::Copy_Atom<CopyOpS2R, TypeC>{}, tiled_t2r_sub);
        cute::Tensor thr_sC_sub =
            tiled_s2r_bias.get_slice(tx).partition_S(cute::flat_divide(
                shared_storage.tensor_sC(), OverlapComputeTile{}));
        cute::Tensor thr_rC_sub =
            cute::make_tensor<TypeC>(cute::shape(thr_rd_sub));

        uint8_t* const stage = reinterpret_cast<uint8_t*>(&shared_storage) +
                               KStagedSmem +
                               wg * 2 * KernelTraits::KEpiBufBytes;
        const int st_off = tx * kGroup;
        const int st_x = (tx / (kBankBytes / kGroup)) % 2 * KVec;
        const bool issuer = KQuantD && tx == 0;
        if (issuer) {
            cute::prefetch_tma_descriptor(&epilogue_params.d_desc);
        }

        int buf_i = 0;
        AccumulatorPipelineState acc_pipe_consumer_state;
        BiasPipelineState bias_pipe_consumer_state;
        while (scheduler.is_valid()) {
            const uint32_t n_idx = scheduler.n_idx();
            const uint32_t block_m_idx = scheduler.m_idx() * KNumCTA + cta_v;
            const TileRows rows =
                tile_rows(scheduler, out_m, block_m_idx, n_idx);
            float alpha = 1.0f;
            if constexpr (HasAlpha) {
                alpha = shared_storage.alpha[scheduler.expert_idx()];
            }
            const int64_t bcol0 = batch_col0(epilogue_params, scheduler);
            const int64_t row_shift = bcol0 - (int64_t)rows.lo * d_ld;
            const int64_t row = (int64_t)rows.row0 + tx;
            const bool row_ok =
                row >= (int64_t)rows.lo && row < (int64_t)rows.hi;
            const int col0 =
                (n_idx * KernelTraits::KBlockN + wg * kCols) / KAccColsPerOut;
            __nv_bfloat162 vals[KQuantD ? kCols / 2 / KAccColsPerOut : 1];
            if constexpr (KGateMul) {
                if (row_ok) {
                    auto* g = reinterpret_cast<uint32_t*>(vals);
                    constexpr int kW =
                        sizeof(cute::uint256_t) / sizeof(uint32_t);
                    constexpr int kE = sizeof(cute::uint256_t) / sizeof(TypeC);
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < kCols / kE; ++i) {
                        copy_to_regs<
                            cute::SM100_LOAD_256bit_CACHE_NOALLOCATION>(
                            *reinterpret_cast<const cute::uint256_t*>(
                                epilogue_params.ptr_gate +
                                gate_row(epilogue_params, rows, row) + bcol0 +
                                col0 + i * kE),
                            reinterpret_cast<uint32_t(&)[kW]>(g[kW * i]));
                    }
                    for (__nv_bfloat162& v : vals) {
                        gate_act(reinterpret_cast<uint32_t&>(v));
                    }
                }
            }
            [[maybe_unused]] uint32_t bias_stage = 0;
            if constexpr (AddBias) {
                bias_pipeline.consumer_wait(bias_pipe_consumer_state);
                bias_stage = bias_pipe_consumer_state.index();
            }
            acc_pipeline.consumer_wait(acc_pipe_consumer_state);
            const uint32_t stage_idx = acc_pipe_consumer_state.index();
            const uint32_t acc =
                cute::raw_pointer_cast(
                    tmem_storage
                        .tmem_accumulators(cute::_, cute::_, cute::_, stage_idx)
                        .data()) +
                ((uint32_t)((warp_idx % cutlass::NumWarpsPerWarpGroup) *
                            cutlass::NumThreadsPerWarp)
                 << KTmemLaneShift) +
                wg * kCols;
            const auto load_unit = [&](int u, uint32_t(&r)[kU]) {
                copy_to_regs<UnitLoad>(acc + u * kU, r);
            };
            const auto consume = [&](int u, const uint32_t(&r)[kU]) {
                if constexpr (KGlu) {
                    uint4 b[kU * sizeof(TypeC) / KVec] = {};
                    if (epilogue_params.ptr_c) {
                        const auto* p = reinterpret_cast<const uint4*>(
                            epilogue_params.ptr_c +
                            n_idx * KernelTraits::KBlockN + wg * kCols +
                            u * kU);
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < kU * sizeof(TypeC) / KVec; ++i) {
                            b[i] = __ldg(p + i);
                        }
                    }
                    const auto acc2 = [&](int i) {
                        return __fadd2_rn(
                            make_float2(__uint_as_float(r[i]),
                                        __uint_as_float(r[i + 1])),
                            __bfloat1622float2(
                                reinterpret_cast<const __nv_bfloat162*>(
                                    b)[i / 2]));
                    };
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < KGluInterleave / 2; ++j) {
                        vals[u * KGluInterleave / 2 + j] =
                            __float22bfloat162_rn(situ_glu(
                                acc2(2 * j), acc2(KGluInterleave + 2 * j),
                                situ.inv_beta, situ.gate_up_scale,
                                situ.inv_linear_beta));
                    }
                } else if constexpr (KQuantD) {
                    CUTLASS_PRAGMA_UNROLL
                    for (int j = 0; j < kU / 2; ++j) {
                        const __nv_bfloat162 x = __floats2bfloat162_rn(
                            act(__uint_as_float(r[2 * j])),
                            act(__uint_as_float(r[2 * j + 1])));
                        __nv_bfloat162& v = vals[u * kU / 2 + j];
                        v = KGateMul ? __hmul2(x, v) : x;
                    }
                } else {
                    const int sub_idx = wg * kUnits + u;
                    if constexpr (KernelTraits::IsSfbUnaligned && !SwapAB) {
                        if (n_idx * cute::size<1>(TileShape{}) +
                                sub_idx * kSubN >=
                            out_n) {
                            return;
                        }
                    }
                    if constexpr (AddBias) {
                        cute::copy(tiled_s2r_bias,
                                   thr_sC_sub(cute::_, cute::_, cute::_,
                                              cute::_0{}, sub_idx, bias_stage),
                                   thr_rC_sub);
                    }
                    cutlass::Array<TypeAccumulate, kN> f;
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < kN; ++i) {
                        f[i] = __uint_as_float(r[i]) * alpha;
                        if constexpr (AddBias && KAct) {
                            f[i] += static_cast<float>(thr_rC_sub[i]);
                        }
                        f[i] = act(f[i]);
                    }
                    auto& d = reinterpret_cast<cutlass::Array<TypeD, kN>&>(
                        *thr_rd_sub.data());
                    d = cutlass::NumericArrayConverter<TypeD, TypeAccumulate,
                                                       kN>::convert(f);
                    if constexpr (AddBias && !KAct) {
                        CUTLASS_PRAGMA_UNROLL
                        for (int i = 0; i < kN; ++i) {
                            d[i] = d[i] + static_cast<TypeD>(thr_rC_sub[i]);
                        }
                    }
                    const auto dst_tile = cute::make_tensor(
                        dst_sub.data() + row_shift, dst_sub.layout());
                    store_rows(
                        tiled_r2g, src_sub,
                        dst_tile((cute::_, cute::_), cute::_, cute::_,
                                 cute::Int<0>{}, sub_idx, block_m_idx, n_idx),
                        dst_coords_sub((cute::_, cute::_), cute::_, cute::_,
                                       cute::Int<0>{}, sub_idx, block_m_idx,
                                       n_idx),
                        rows);
                }
            };
            const bool ovlp_wg =
                kOvlpUnits > 0 && wg == 1 - (int)(stage_idx % 2);
            const auto run = [&](auto backwards) {
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < kUnits; ++i) {
                    const int u =
                        decltype(backwards)::value ? kUnits - 1 - i : i;
                    const bool last_ovlp = ovlp_wg && i == kOvlpUnits - 1;
                    uint32_t r[kU];
                    load_unit(u, r);
                    if (!KernelTraits::SkipTmemFence || last_ovlp) {
                        cutlass::arch::fence_view_async_tmem_load();
                    }
                    if (KernelTraits::KOverlapSingleLoad && last_ovlp) {
                        overlap_arrive(shared_storage, cta_v, wg);
                    }
                    consume(u, r);
                    if (!KernelTraits::KOverlapSingleLoad && last_ovlp) {
                        overlap_arrive(shared_storage, cta_v, wg);
                    }
                }
            };
            if (ovlp_wg && stage_idx % 2 == 0) {
                run(cute::true_type{});
            } else {
                run(cute::false_type{});
            }
            if constexpr (KernelTraits::SkipTmemFence) {
                cutlass::arch::fence_view_async_tmem_load();
            }
            acc_pipeline.consumer_release(acc_pipe_consumer_state);
            ++acc_pipe_consumer_state;
            if constexpr (AddBias) {
                bias_pipeline.consumer_release(bias_pipe_consumer_state);
                ++bias_pipe_consumer_state;
            }

            if constexpr (KQuantD) {
                const int32_t box_row =
                    (int32_t)((int64_t)rows.row0 - (int64_t)rows.lo);
                SfWord sf_word = 0;
                CUTLASS_PRAGMA_UNROLL
                for (int g = 0; g < kGroups; ++g) {
                    const __nv_bfloat162* v = &vals[g * kGroup / 2];
                    const uint32_t m = exp8_pair(abs_max<kGroup / 2>(v));
                    const uint32_t e =
                        scale_of_exp8(::max(m & KLowHalfMask, m >> KHalfBits));
                    sf_word |= (SfWord)(e << (KBitsPerByte * g));
                    const uint32_t sc_bits =
                        multiplier_bits(e) * KReplicateHalf;
                    const __nv_bfloat162 sc =
                        reinterpret_cast<const __nv_bfloat162&>(sc_bits);
                    uint32_t q[kGroup / KFp8PerWord];
                    CUTLASS_PRAGMA_UNROLL
                    for (int i = 0; i < kGroup / KFp8PerWord; ++i) {
                        q[i] = e4m3x4(v[2 * i], v[2 * i + 1], sc);
                    }
                    const uint4 lo =
                        make_uint4(q[0], q[1], q[2], q[KQuadRegs - 1]);
                    const uint4 hi =
                        make_uint4(q[KQuadRegs], q[KQuadRegs + 1],
                                   q[KQuadRegs + 2], q[2 * KQuadRegs - 1]);
                    if (box_row < 0) {
                        if (row_ok) {
                            uint4* dst = reinterpret_cast<uint4*>(
                                reinterpret_cast<uint8_t*>(
                                    epilogue_params.ptr_d) +
                                d_row(epilogue_params, rows, row) + bcol0 +
                                col0 + g * kGroup);
                            dst[0] = lo;
                            dst[1] = hi;
                        }
                        continue;
                    }
                    uint8_t* buf = stage + buf_i * KernelTraits::KEpiBufBytes;
                    *reinterpret_cast<uint4*>(buf + st_off + st_x) = lo;
                    *reinterpret_cast<uint4*>(buf + st_off + (st_x ^ KVec)) =
                        hi;
                    cutlass::arch::fence_view_async_shared();
                    if (issuer) {
                        cute::tma_store_wait<0>();
                    }
                    cutlass::arch::NamedBarrier::sync(
                        cutlass::NumThreadsPerWarpGroup, KEpiBarrier + wg);
                    if (issuer) {
                        cute::SM90_TMA_STORE_3D::copy(
                            &epilogue_params.d_desc, buf, col0 + g * kGroup,
                            box_row,
                            KernelTraits::KernelType == KernelMode::Batch
                                ? (int32_t)scheduler.expert_idx()
                                : 0);
                        cute::tma_store_arrive();
                    }
                    buf_i ^= 1;
                }
                if (row_ok) {
                    *reinterpret_cast<SfWord*>(
                        epilogue_params.ptr_sfd +
                        sf_offset(epilogue_params, rows, row, bcol0 + col0)) =
                        sf_word;
                }
            }
            scheduler.advance();
        }
        if (issuer) {
            bulk_store_wait_all();
        }
    }
}

}  // namespace halops
