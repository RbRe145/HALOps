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

#include "cutlass/arch/arch.h"
#include "cutlass/cluster_launch.hpp"
#include "kernel/gemm/epilogue.cuh"
#include "kernel/gemm/gemm_launch_check.cuh"
#include "kernel/gemm/gemm_utils.h"
#include "kernel/gemm/kernel.cuh"
#include "kernel/gemm/mainloop_fwd.cuh"
#include "kernel/gemm/tile_scheduler.cuh"

namespace halops {

template <typename KernelTraits, typename MainloopParams,
          typename EpilogueParams, typename SchedulerParams>
void LaunchGemmKernel(dim3 dim_grid, dim3 dim_cluster, dim3 dim_block,
                      int smem_size, cudaStream_t stream,
                      const MainloopParams& mainloop_params,
                      const EpilogueParams& epilogue_params,
                      const SchedulerParams& scheduler_params) {
    auto* kernel_ptr = &gemm_kernel<KernelTraits, MainloopParams,
                                    EpilogueParams, SchedulerParams>;
    CUTE_CHECK_ERROR(cudaFuncSetAttribute(
        kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

    void* kernel_params[] = {
        const_cast<void*>(reinterpret_cast<void const*>(&mainloop_params)),
        const_cast<void*>(reinterpret_cast<void const*>(&epilogue_params)),
        const_cast<void*>(reinterpret_cast<void const*>(&scheduler_params)),
    };
    cutlass::Status status = cutlass::ClusterLauncher::launch(
        dim_grid, dim_cluster, dim_block, smem_size, stream,
        reinterpret_cast<void const*>(kernel_ptr), kernel_params,
        KernelTraits::KUsePdl);
    TORCH_CHECK(status == cutlass::Status::kSuccess,
                "failed to launch the gemm kernel");
}

template <typename TypeA, typename TypeB, typename TypeC, typename TypeD,
          typename TypeSF, typename TypeAccumulate, typename KernelConfig,
          bool NarrowA, bool UsePdl>
void gemm_impl_body(GemmParams& params, const int sm_count,
                    cudaStream_t stream) {
    using KernelTraits =
        GemmKernelTraits<TypeA, TypeB, TypeC, TypeD, TypeSF, TypeAccumulate,
                         KernelConfig, NarrowA, UsePdl>;
    using MainloopParams = typename CollectiveMainloop<KernelTraits>::Params;
    using EpilogueParams = typename CollectiveEpilogue<KernelTraits>::Params;
    using Scheduler = TileScheduler<KernelTraits>;
    using SchedulerParams = typename Scheduler::Params;

    using ClusterShape_MNK = typename KernelTraits::ClusterShape_MNK;
    static constexpr int KCTAsPerCluster = cute::size(ClusterShape_MNK{});
    const int raw_sm_count = sm_count > 0 ? sm_count : GetSmCount();
    const int runtime_sm_count =
        (raw_sm_count / KCTAsPerCluster) * KCTAsPerCluster;
    int M = params.m;
    int N = params.n;
    int K = params.k;
    int num_experts = params.num_experts;

    CheckGemmKernelLaunchParams<KernelTraits>(params, runtime_sm_count);

    static constexpr bool SwapAB = KernelTraits::SwapAB;

    int MMA_M = SwapAB ? N : M;
    int MMA_N = SwapAB ? M : N;

    constexpr int TileSF_N =
        cute::size<1>(typename KernelTraits::TileShape_SF{});
    int N_sfb = KernelTraits::IsCtaN64
                    ? cutlass::ceil_div(N, TileSF_N) * TileSF_N
                    : cutlass::ceil_div(N, KernelTraits::KBlockN) * TileSF_N;

    cute::Layout layout_A =
        SwapAB ? cute::make_layout(cute::make_shape(N, K, num_experts),
                                   cute::make_stride(K, cute::Int<1>{}, N * K))
               : cute::make_layout(cute::make_shape(M, K, 1),
                                   cute::make_stride(K, cute::Int<1>{}, 0));
    cute::Layout layout_B =
        SwapAB ? cute::make_layout(cute::make_shape(M, K, 1),
                                   cute::make_stride(K, cute::Int<1>{}, 0))
               : cute::make_layout(cute::make_shape(N, K, num_experts),
                                   cute::make_stride(K, cute::Int<1>{}, N * K));
    cute::Layout layout_C = cute::make_layout(
        cute::make_shape(M, N), cute::make_stride(N, cute::Int<1>{}));

    const int M_sf = AlignSfM(M);
    typename KernelTraits::LayoutSFA layout_SFA =
        SwapAB ? KernelTraits::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
                     cute::make_shape(MMA_M, M_sf, K, num_experts))
               : KernelTraits::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
                     cute::make_shape(M_sf, N, K, 1));
    typename KernelTraits::LayoutSFB layout_SFB =
        SwapAB ? KernelTraits::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
                     cute::make_shape(MMA_M, M_sf, K, 1))
               : KernelTraits::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
                     cute::make_shape(M_sf, N_sfb, K, num_experts));

    MainloopParams mainloop_params =
        CollectiveMainloop<KernelTraits>::to_underlying_arguments(
            {SwapAB ? static_cast<TypeA const*>(params.ptr_b)
                    : static_cast<TypeA const*>(params.ptr_a),
             SwapAB ? static_cast<TypeB const*>(params.ptr_a)
                    : static_cast<TypeB const*>(params.ptr_b),
             SwapAB ? static_cast<TypeSF const*>(params.ptr_sfb)
                    : static_cast<TypeSF const*>(params.ptr_sfa),
             SwapAB ? static_cast<TypeSF const*>(params.ptr_sfa)
                    : static_cast<TypeSF const*>(params.ptr_sfb),
             layout_A, layout_B, layout_SFA, layout_SFB, params.k, params.m,
             num_experts});

    EpilogueParams epilogue_params =
        CollectiveEpilogue<KernelTraits>::to_underlying_arguments(
            {static_cast<TypeC const*>(params.ptr_c),
             static_cast<TypeD*>(params.ptr_d), params.m, params.n,
             params.num_experts, params.ptr_alpha,
             static_cast<uint8_t*>(params.ptr_sfd),
             static_cast<TypeC const*>(params.ptr_gate),
             KernelTraits::KernelType == KernelMode::Batch
                 ? params.max_m_per_expert
                 : params.m,
             params.situ, params.gate_ld});

    int scheduler_m = SwapAB ? N : M;
    int scheduler_n = SwapAB ? M : N;
    SchedulerParams scheduler_params = Scheduler::to_underlying_arguments(
        scheduler_m, scheduler_n, params.num_experts, params.max_m_per_expert,
        params.masked_m, params.expert_ids);

    static_assert(sizeof(typename KernelTraits::SharedStorage) <=
                      cutlass::arch::sm100_smem_capacity_bytes,
                  "SMEM usage exceeded capacity");
    static_assert(
        KernelTraits::KSmemBytes <= cutlass::arch::sm100_smem_capacity_bytes,
        "SMEM usage exceeded capacity");

    int smem_size = cutlass::arch::sm100_smem_capacity_bytes;

    dim3 dimBlock(KernelTraits::KThreads);
    auto cluster_shape = ClusterShape_MNK{};
    dim3 dimCluster(cute::size<0>(cluster_shape), cute::size<1>(cluster_shape),
                    cute::size<2>(cluster_shape));

    int num_clusters = runtime_sm_count / KCTAsPerCluster;
    dim3 dimGrid(dimCluster.x, num_clusters * dimCluster.y);

    LaunchGemmKernel<KernelTraits>(dimGrid, dimCluster, dimBlock, smem_size,
                                   stream, mainloop_params, epilogue_params,
                                   scheduler_params);
    cudaError_t cuda_status = cudaGetLastError();
    if (cuda_status != cudaSuccess) {
        TORCH_CHECK(false, "CUDA error: ", cudaGetErrorString(cuda_status));
    }
}

template <typename TypeA, typename TypeB, typename TypeC, typename TypeD,
          typename TypeSF, typename TypeAccumulate, typename KernelConfig,
          bool UsePdl>
void gemm_impl_for_pdl(GemmParams& params, const int sm_count,
                       cudaStream_t stream) {
    using Traits = GemmKernelTraits<TypeA, TypeB, TypeC, TypeD, TypeSF,
                                    TypeAccumulate, KernelConfig,
                                    /*NarrowA_=*/true, UsePdl>;
    if constexpr (Traits::KNarrowA) {
        if (CollectiveMainloop<Traits>::NarrowARows(params.m,
                                                    params.num_experts) > 0) {
            gemm_impl_body<TypeA, TypeB, TypeC, TypeD, TypeSF, TypeAccumulate,
                           KernelConfig, /*NarrowA=*/true, UsePdl>(
                params, sm_count, stream);
            return;
        }
    }
    gemm_impl_body<TypeA, TypeB, TypeC, TypeD, TypeSF, TypeAccumulate,
                   KernelConfig, /*NarrowA=*/false, UsePdl>(params, sm_count,
                                                            stream);
}

template <typename TypeA, typename TypeB, typename TypeC, typename TypeD,
          typename TypeSF, typename TypeAccumulate, typename KernelConfig>
void gemm_impl(GemmParams& params, const int sm_count = -1,
               cudaStream_t stream = 0) {
    if (params.use_pdl) {
        gemm_impl_for_pdl<TypeA, TypeB, TypeC, TypeD, TypeSF, TypeAccumulate,
                          KernelConfig, /*UsePdl=*/true>(params, sm_count,
                                                         stream);
    } else {
        gemm_impl_for_pdl<TypeA, TypeB, TypeC, TypeD, TypeSF, TypeAccumulate,
                          KernelConfig, /*UsePdl=*/false>(params, sm_count,
                                                          stream);
    }
}

}  // namespace halops
