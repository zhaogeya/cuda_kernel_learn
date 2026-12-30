#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cstdint>
#include <cstddef>


// M 256, N 256, K 128
// TMA + Pipeline
namespace{
    // constexpr uint32_t MmaK = 128;

    constexpr uint32_t kBlockM = 128;
    constexpr uint32_t kBlockN = 128;
    constexpr uint32_t kBlockK = 64;

    constexpr uint32_t WarpSize = 32;

    constexpr uint32_t kMmaK = 16;
    constexpr uint32_t kTmemColumn = 128;

    constexpr uint32_t Pipeline = 2;

    constexpr uint32_t kInstructionDesc = (1u << 4) | ((kBlockN >> 3) << 17) | ((kBlockM >> 4) << 24);

    //128B swizzle
    __device__ __forceinline__ uint32_t swizzled_offload(const uint32_t row, uint32_t k){
        return (k ^ ((row & 7) << 3)) + row * kBlockK;
    }


    __device__ __forceinline__ uint64_t make_desc(const __half* start){
        constexpr uint64_t LBO = 1;
        constexpr uint64_t SBO = 1024;
        constexpr uint64_t SwizzleMode = 2;
        constexpr uint64_t kVersion = 1;

        const auto addr = static_cast<uint32_t>(__cvta_generic_to_shared(start));

        return ((addr & 0x3ffff) >> 4) | (LBO << 16) | ((SBO >> 4) << 32) | (kVersion << 46) | (SwizzleMode << 61); 
    }

    __device__ __forceinline__ void mma_fp16(const uint32_t addr,const uint64_t a_desc, const uint64_t b_desc, bool accumulate){
        asm volatile(
            "{.reg .pred use_acc;\n\t"
            "setp.ne.u32 use_acc, %4, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %5, %5, %5}, use_acc; }"
            :: "r"(addr), "l"(a_desc), "l"(b_desc), "r"(kInstructionDesc),
            "r"(static_cast<uint32_t>(accumulate)), "r"(0u)
            : "memory"
        );
    }


    __device__ __forceinline__ void load_tmem(const uint32_t warp_tmem, uint32_t (&row)[kBlockN]){
        asm volatile(
            "tcgen05.ld.sync.aligned.32x32b.x128.b32"
            "{%0, %1, %2, %3, %4, %5, %6, %7,"
            "%8, %9, %10, %11, %12, %13, %14, %15,"
            "%16, %17, %18, %19, %20, %21, %22, %23,"
            "%24, %25, %26, %27, %28, %29, %30, %31,"
            "%32, %33, %34, %35, %36, %37, %38, %39,"
            "%40, %41, %42, %43, %44, %45, %46, %47,"
            "%48, %49, %50, %51, %52, %53, %54, %55,"
            "%56, %57, %58, %59, %60, %61, %62, %63,"
            "%64, %65, %66, %67, %68, %69, %70, %71,"
            "%72, %73, %74, %75, %76, %77, %78, %79,"
            "%80, %81, %82, %83, %84, %85, %86, %87,"
            "%88, %89, %90, %91, %92, %93, %94, %95,"
            "%96, %97, %98, %99, %100, %101, %102, %103,"
            "%104, %105, %106, %107, %108, %109, %110, %111,"
            "%112, %113, %114, %115, %116, %117, %118, %119,"
            "%120, %121, %122, %123, %124, %125, %126, %127}, [%128];\n\t"
            "tcgen05.wait::ld.sync.aligned;"
            : "=r"(row[0]), "=r"(row[1]), "=r"(row[2]), "=r"(row[3]), "=r"(row[4]), "=r"(row[5]), "=r"(row[6]), "=r"(row[7]),
            "=r"(row[8]), "=r"(row[9]), "=r"(row[10]), "=r"(row[11]), "=r"(row[12]), "=r"(row[13]), "=r"(row[14]), "=r"(row[15]),
            "=r"(row[16]), "=r"(row[17]), "=r"(row[18]), "=r"(row[19]), "=r"(row[20]), "=r"(row[21]), "=r"(row[22]), "=r"(row[23]),
            "=r"(row[24]), "=r"(row[25]), "=r"(row[26]), "=r"(row[27]), "=r"(row[28]), "=r"(row[29]), "=r"(row[30]), "=r"(row[31]),
            "=r"(row[32]), "=r"(row[33]), "=r"(row[34]), "=r"(row[35]), "=r"(row[36]), "=r"(row[37]), "=r"(row[38]), "=r"(row[39]),
            "=r"(row[40]), "=r"(row[41]), "=r"(row[42]), "=r"(row[43]), "=r"(row[44]), "=r"(row[45]), "=r"(row[46]), "=r"(row[47]),
            "=r"(row[48]), "=r"(row[49]), "=r"(row[50]), "=r"(row[51]), "=r"(row[52]), "=r"(row[53]), "=r"(row[54]), "=r"(row[55]),
            "=r"(row[56]), "=r"(row[57]), "=r"(row[58]), "=r"(row[59]), "=r"(row[60]), "=r"(row[61]), "=r"(row[62]), "=r"(row[63]),
            "=r"(row[64]), "=r"(row[65]), "=r"(row[66]), "=r"(row[67]), "=r"(row[68]), "=r"(row[69]), "=r"(row[70]), "=r"(row[71]),
            "=r"(row[72]), "=r"(row[73]), "=r"(row[74]), "=r"(row[75]), "=r"(row[76]), "=r"(row[77]), "=r"(row[78]), "=r"(row[79]),
            "=r"(row[80]), "=r"(row[81]), "=r"(row[82]), "=r"(row[83]), "=r"(row[84]), "=r"(row[85]), "=r"(row[86]), "=r"(row[87]),
            "=r"(row[88]), "=r"(row[89]), "=r"(row[90]), "=r"(row[91]), "=r"(row[92]), "=r"(row[93]), "=r"(row[94]), "=r"(row[95]),
            "=r"(row[96]), "=r"(row[97]), "=r"(row[98]), "=r"(row[99]), "=r"(row[100]), "=r"(row[101]), "=r"(row[102]), "=r"(row[103]),
            "=r"(row[104]), "=r"(row[105]), "=r"(row[106]), "=r"(row[107]), "=r"(row[108]), "=r"(row[109]), "=r"(row[110]), "=r"(row[111]),
            "=r"(row[112]), "=r"(row[113]), "=r"(row[114]), "=r"(row[115]), "=r"(row[116]), "=r"(row[117]), "=r"(row[118]), "=r"(row[119]),
            "=r"(row[120]), "=r"(row[121]), "=r"(row[122]), "=r"(row[123]), "=r"(row[124]), "=r"(row[125]), "=r"(row[126]), "=r"(row[127])
            : "r"(warp_tmem)
            : "memory"
        );
    }


    __global__ __launch_bounds__(kBlockM) void gemm_v5(const __half* a, const __half* b, __half* d, int Mmam, int Mman, int MmaK,const __grid_constant__ CUtensorMap a_tensormap,const __grid_constant__ CUtensorMap b_tensormap, const __grid_constant__ CUtensorMap d_tensormap){
        __shared__ __align__(1024) __half a_smem[kBlockM * kBlockK];
        __shared__ __align__(1024) __half b_smem[kBlockN * kBlockK];
        extern __shared__ __align__(1024) __half a_b_solt[];

        __half* a_slot = a_b_solt;
        __half* b_slot = a_b_solt + kBlockK * kBlockM;

        // __shared__ __align__(1024) __half d_smem[kBlockM * kBlockN];  //share mem不够用，所以a、b复用

        __half* a_container[Pipeline] = {a_smem, a_slot};
        __half* b_container[Pipeline] = {b_smem, b_slot};
        // __half* b_container = &b_smem;

        __shared__ __align__(8) uint64_t mma_bar;
        __shared__ __align__(8) uint64_t tma_bar[Pipeline];

        uint32_t tid = threadIdx.x;
        uint32_t warp = tid / WarpSize;
        uint32_t lane = tid % WarpSize;
        
        uint32_t bidx = blockIdx.x;
        uint32_t bidy = blockIdx.y;

        __shared__ uint32_t tmem_addr;

        uint32_t mma_barrier = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_bar));
        // const uint32_t mma_barrier[Pipeline];
        uint32_t tma_barrier[Pipeline];

        for(int p = 0; p < Pipeline; p++){
            // const auto mma_barrier[p] = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_bar[p]));
            // const auto mma_barrier1 = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_bar[1]));
            tma_barrier[p] = static_cast<uint32_t>(__cvta_generic_to_shared(&tma_bar[p]));
            if(tid == 0){
                asm volatile(
                    "mbarrier.init.shared::cta.b64 [%0], 1;"
                    :: "r"(tma_barrier[p]) : "memory"
                );
                asm volatile(
                    "fence.proxy.async.shared::cta;\n\t"
                    "fence.mbarrier_init.release.cluster;"
                    ::: "memory"
                );
            }
            __syncthreads();
        }

        if(tid == 0){
            asm volatile(
                "mbarrier.init.shared::cta.b64  [%0], 1;"
                :: "r"(mma_barrier) : "memory"
            );
            asm volatile(
                "fence.proxy.async.shared::cta;\n\t"
                "fence.mbarrier_init.release.cluster;"
                ::: "memory"
            );
        }
        __syncthreads();

        uint32_t pipe = 0;
        uint32_t next_pipe = (pipe + 1) % Pipeline;
        uint32_t stage[Pipeline] = {0};
        // for(int p = 0; p < Pipeline; p++){
            // const auto mma_barrier = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_bar[pipe]));
            // // const auto mma_barrier1 = static_cast<uint32_t>(__cvta_generic_to_shared(&mma_bar[1]));
            // const auto tma_barrier = static_cast<uint32_t>(__cvta_generic_to_shared(&tma_bar[pipe]));
            // const auto tma_barrier1 = static_cast<uint32_t>(__cvta_generic_to_shared(&tma_bar[1]));
            
            if(warp == 0){
                uint32_t tmem_base = __cvta_generic_to_shared(&tmem_addr);
                asm volatile(
                    "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                    :: "r"(tmem_base), "n"(kTmemColumn) : "memory"
                );
            }

            __syncthreads();
            const auto tmem = tmem_addr;
            uint32_t m_start = bidx * kBlockM;
            uint32_t n_start = bidy * kBlockN;

            // const __half* a_row = a + (m_start + tid) * MmaK;
            // const __half* b_row = b + (n_start + tid) * MmaK;

            const uint32_t expect_count = (kBlockM + kBlockN)* kBlockK * sizeof(__half);

            if(tid == 0){
                asm volatile(
                    "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                    :: "r"(tma_barrier[pipe]), "r"(expect_count) : "memory"
                );
                //先装满一个smem
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n\t"
                    :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(a_container[pipe]))), "l"(&a_tensormap), "r"(0), "r"(m_start), "r"(tma_barrier[pipe]) : "memory"
                );
                asm volatile(
                    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n\t"
                    :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(b_container[pipe]))), "l"(&b_tensormap), "r"(0), "r"(n_start), "r"(tma_barrier[pipe]) : "memory"
                );
            }


            for(int loop = 0; loop < MmaK / kBlockK; loop++){
                // for(int k = 0; k < kBlockK; k++){
                //     uint32_t dst = swizzled_offload(tid, k);
                //     a_smem[dst] = a_row[k + loop * kBlockK];
                //     b_smem[dst] = b_row[k + loop * kBlockK];
                // }

                //TMA

                // const auto a_container = next_pipe ? __cvta_generic_to_shared(&a_slot) : __cvta_generic_to_shared(&a_smem);
                // const auto b_container = next_pipe ? __cvta_generic_to_shared(&b_slot) : __cvta_generic_to_shared(&b_smem);



                if(tid == 0 && loop+1 < MmaK / kBlockK){
                    // const auto a_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(a_smem));
                    // const auto b_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(b_smem));
                    //Pipeline = 2的时候正确, 大于2的时候最好是全都用动态共享内存容易设置偏移
                    
                    asm volatile(
                        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                        :: "r"(tma_barrier[next_pipe]), "r"(expect_count) : "memory"
                    );

                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                        :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(a_container[next_pipe]))), "l"(&a_tensormap), "r"((loop+1) * kBlockK), "r"(m_start), "r"(tma_barrier[next_pipe]) : "memory"
                    );
                    asm volatile(
                        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                        :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(b_container[next_pipe]))), "l"(&b_tensormap), "r"((loop+1) * kBlockK), "r"(n_start), "r"(tma_barrier[next_pipe]) : "memory"
                    );
                }

                asm volatile(
                    "{.reg .pred ready;\n\t"
                    "wait_tma: \n\t"
                    "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;"
                    "@!ready bra wait_tma;}"
                    :: "r"(tma_barrier[pipe]), "r"(stage[pipe]) : "memory"
                );

                asm volatile(
                    "fence.proxy.async.shared::cta;" ::: "memory"
                );
                __syncthreads();
                asm volatile(
                    "tcgen05.fence::after_thread_sync;\n\t"
                );

                if(tid == 0){
                    uint32_t loop_offset = loop * kBlockK;
                    #pragma unroll
                    for(int k = 0; k < kBlockK; k += kMmaK){
                        mma_fp16(tmem, make_desc(a_container[pipe] + k), make_desc(b_container[pipe] + k), (loop_offset + k) != 0);
                    }

                    asm volatile(
                        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                        :: "r"(mma_barrier) : "memory"
                    );
                }

                asm volatile(
                    "{.reg .pred ready;\n\t"
                    "wait_mma:\n\t"
                    "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n\t"
                    "@!ready bra wait_mma;\n\t"
                    "tcgen05.fence::after_thread_sync; }"
                    :: "r"(mma_barrier), "r"(static_cast<uint32_t>(loop % 2)) : "memory"
                );

                stage[pipe] ^= 1;
                next_pipe = pipe;
                pipe = (pipe + 1) % Pipeline;
            }

            uint32_t d_row[kBlockN];

            uint32_t warp_tmem = ((warp * WarpSize) << 16) + tmem;
            load_tmem(warp_tmem, d_row);

            constexpr uint32_t kStoreN = 128 / sizeof(__half);  //64个元素 = 128B Swizzle
            // __half* d_out = d + (m_start + tid) * Mman + n_start;
            for(int epoch = 0; epoch < kBlockN / kStoreN; epoch++){
                __half* d_smem = epoch == 0 ? a_smem : b_smem;
                for(int col = 0; col < kStoreN; col++){
                    // d_out[k] = __float_to_half(d_row[])
                    uint32_t dst = swizzled_offload(tid, col);
                    d_smem[dst] = __float2half_rn(__uint_as_float(d_row[col + epoch * kStoreN]));
                }

                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();

                if(tid == 0){

                    const auto d_smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(d_smem));

                    asm volatile(
                        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                        :: "l"(&d_tensormap), "r"(n_start + epoch * kStoreN), "r"(m_start), "r"(d_smem_addr) : "memory"
                    );
                    asm volatile(
                        "cp.async.bulk.commit_group;\n\t"
                        "cp.async.bulk.wait_group 0;"
                        ::: "memory"
                    );
                }
            }

            // asm volatile(
            //     "fence."
            // )
            __syncthreads();
        // }

       

        if(warp == 0){
            asm volatile(
                "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned; \n\t"
                "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                :: "r"(tmem), "r"(kTmemColumn) : "memory"
            );
        }
    }
}

cudaError_t launch_gemm_v5(const __half* a, const __half* b, __half* d, int m, int n, int k, cudaStream_t stream = nullptr){
    if(m <= 0 || n <= 0 || k <= 0 || m % kBlockM != 0 || n % kBlockN != 0 || k % 64!= 0)
        return cudaErrorInvalidValue;
    CUtensorMap __align__(128) a_tensormap;
    CUtensorMap __align__(128) b_tensormap;
    CUtensorMap __align__(128) d_tensormap;
    const uint64_t aglobalDim[] = {static_cast<uint64_t>(k), static_cast<uint64_t>(m)};
    const uint64_t bglobalDim[] = {static_cast<uint64_t>(k), static_cast<uint64_t>(n)};
    const uint64_t dglobalDim[] = {static_cast<uint64_t>(n), static_cast<uint64_t>(m)};
    const uint64_t globalStrides[] {static_cast<uint64_t>(k) * sizeof(__half)};
    const uint64_t dglobalStrides[] {static_cast<uint64_t>(n) * sizeof(__half)};
    const uint32_t aboxDim[] = {kBlockK, kBlockM};
    const uint32_t bboxDim[] = {kBlockK, kBlockN};
    const uint32_t dboxDim[] = {64, kBlockM};
    const uint32_t elementStrides[] = {1, 1};
    auto interleave = CU_TENSOR_MAP_INTERLEAVE_NONE;
    auto swizzle    = CU_TENSOR_MAP_SWIZZLE_128B;
    auto l2hint     = CU_TENSOR_MAP_L2_PROMOTION_NONE;
    auto oob        = CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE;
    auto curesult = cuTensorMapEncodeTiled(
        &a_tensormap,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        2,
        const_cast<__half*>(a),
        aglobalDim,
        globalStrides,
        aboxDim,
        elementStrides,
        interleave,
        swizzle,
        l2hint,
        oob
    );
    if(curesult != CUDA_SUCCESS)
        return cudaErrorInvalidValue;

    curesult = cuTensorMapEncodeTiled(
        &b_tensormap,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        2,
        const_cast<__half*>(b),
        bglobalDim,
        globalStrides,
        bboxDim,
        elementStrides,
        interleave,
        swizzle,
        l2hint,
        oob
    );
    if(curesult != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    curesult = cuTensorMapEncodeTiled(
        &d_tensormap,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
        2,
        const_cast<__half*>(d),
        dglobalDim,
        dglobalStrides,
        dboxDim,
        elementStrides,
        interleave,
        swizzle,
        l2hint,
        oob
    );
    if(curesult != CUDA_SUCCESS)
        return cudaErrorInvalidValue;

    const size_t ESmemSize = kBlockK * (kBlockM + kBlockN) * sizeof(__half);
    const auto status = cudaFuncSetAttribute(
        gemm_v5, cudaFuncAttributeMaxDynamicSharedMemorySize, ESmemSize);
    if (status != cudaSuccess) return status;
    const dim3 grid(m / kBlockM, n / kBlockN);
    gemm_v5<<<grid, kBlockM, ESmemSize, stream>>>(a, b, d, m, n, k, a_tensormap, b_tensormap, d_tensormap);
    return cudaGetLastError();
}

