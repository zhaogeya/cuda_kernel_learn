#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cstddef>
#include <cstdint>

namespace{
    // Mma-M：只能选 `{64, 128}`
    // Mma-N：8 ≤ N ≤ 256，步长 8（8, 16, 24, …, 256）
    // tcgen05.mma/wgmma/mma基本上都是k维度为256B,也就是一次gemm，fp16 k=16，fp32 k=8,int8 k=32
    constexpr uint32_t kBlockK = 64;    //fp16 * 64 = 128B, 为了对齐128B Swizzle
    constexpr uint32_t kBlockM = 128;
    constexpr uint32_t kBlockN = 128;
    constexpr uint32_t ktileK = 16;
    constexpr uint32_t WarpSize = 32;
    constexpr uint32_t WarpGroup = 128;
    constexpr uint32_t Pipeline = 2;
    constexpr uint32_t CtaNum = 148;

    // constexpr uint32_t kTmemColumn = 512;
    constexpr uint32_t InstructionDesc = (1u << 4) | ((kBlockN >> 3) << 17) | ((kBlockM >> 4) << 24);

    //128B Swizzle
    __device__ __forceinline__ uint32_t swizzled_128B(const uint32_t row, const uint32_t k){
        return (k ^ (row & 7) << 3) + row * kBlockK;
    }

    __device__ __forceinline__ uint64_t make_desc(__half* op){
        uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(op));
        constexpr uint64_t LBO = 1;
        constexpr uint64_t SBO = 1024;
        constexpr uint64_t kVersion = 1;
        constexpr uint64_t SwizzleModel = 2;
        return ((addr & 0x3ffff) >> 4) | (LBO << 16) | ((SBO >> 4) << 32) 
        | (kVersion << 46) | (SwizzleModel << 61);
    }

    __device__ __forceinline__ void mma_fp16(uint32_t t_mem, uint64_t a_desc, uint64_t b_desc,uint32_t accumulate){
        asm volatile(
            "{.reg .pred use_acc;\n\t"
            "setp.ne.u32 use_acc, %4, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %5, %5, %5}, use_acc;\n\t}"
            :: "r"(t_mem), "l"(a_desc), "l"(b_desc), "r"(InstructionDesc),
            "r"(accumulate), "r"(0u) : "memory"
        );
    }

    __device__ __forceinline__ void load_tmem(uint32_t t_mem, uint32_t (&row)[kBlockN]){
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
            : "r"(t_mem)
            : "memory"
        );
    }

    __device__ __forceinline__ void tma_store(const CUtensorMap* tmap, uint32_t dim0, uint32_t dim1, const __half* smem){
        
        const auto smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        asm volatile(
            "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n\t"
            :: "l"(tmap), "r"(dim0), "r"(dim1), "r"(smem_addr) : "memory"
        );
    }

    __device__ __forceinline__ void mbar_init(uint64_t& bar){
        uint32_t barrier = static_cast<uint32_t>(__cvta_generic_to_shared(&bar));
        asm volatile(
            "mbarrier.init.shared::cta.b64 [%0], 1;"
            :: "r"(barrier) : "memory"
        );
        // asm volatile(
        //     "fence.proxy.async.shared::cta;\n\t"
        //     "fence.mbarrier_init.release.cluster;"
        //     ::: "memory"
        // );
    }

    __device__ __forceinline__ void arrive_expect_tx(uint64_t& mbar, uint32_t datasize){
        const auto mbarrier = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
        asm volatile(
            "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
            :: "r"(mbarrier), "r"(datasize) : "memory"
        );
    }

    __device__ __forceinline__ void tma_load(__half* smem, uint64_t& mbar, const CUtensorMap* tmap, uint32_t start_1, uint32_t start_2){
        const auto mbarrier = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
        const auto smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        asm volatile(
            "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n\t"
            :: "r"(smem_addr), "l"(tmap), "r"(start_1), "r"(start_2), "r"(mbarrier) : "memory"
        );
    }

    __device__ __forceinline__ void fence_proxy(){
        asm volatile(
            "fence.proxy.async.shared::cta;\n\t"
            ::: "memory"
        );
    }

    __device__ __forceinline__ __half* addr_off(__half* addr, uint32_t offset, uint32_t size){
        return addr + offset * kBlockK * size;
    }

    __device__ __forceinline__ void wait_mbar(uint64_t& mbar, uint32_t phase){ 
        const auto mbarr = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar));
        asm volatile(
            "{.reg .pred ready;\n\t"
            "wait_mbar:"
            "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n\t"
            "@!ready bra wait_mbar;}"
            :: "r"(mbarr), "r"(phase) : "memory"
        );
    }

    __device__ __forceinline__ void warp_sync(){
        asm volatile(
            "bar.warp.sync 0xffffffff;"
            ::: "memory"
        );
    }

    __device__ __forceinline__ void tmem_alloc(uint32_t& tmem_addr, uint32_t ncols){
        uint32_t tmem = static_cast<uint32_t>(__cvta_generic_to_shared(&tmem_addr));
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
            :: "r"(tmem), "r"(ncols) : "memory"
        );
    }

    __device__ __forceinline__ void mma_commit(uint64_t& barr){
        const auto mma_bar = static_cast<uint32_t>(__cvta_generic_to_shared(&barr));
        asm volatile(
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
            :: "r"(mma_bar) : "memory"
        );
    }

    __device__ __forceinline__ void tmem_dealloc(uint32_t tmem_addr, uint32_t ncols){

        asm volatile(
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned; \n\t"
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
            :: "r"(tmem_addr), "r"(ncols) : "memory"
        );
    }

    __device__ __forceinline__ void mbar_arrive(uint64_t& bar){
        uint32_t addr = static_cast<uint32_t>(
            __cvta_generic_to_shared(&bar)
        );

        asm volatile(
            "mbarrier.arrive.shared::cta.b64 _, [%0];"
            :: "r"(addr) : "memory"
        );
    }

    __global__ void gemm_v8(const __half* a, const __half* b, __half* d, uint32_t m, uint32_t n, uint32_t k, const __grid_constant__ CUtensorMap a_tmap, const __grid_constant__ CUtensorMap b_tmap, const __grid_constant__ CUtensorMap d_tmap){
        const uint32_t tid = threadIdx.x;
        const uint32_t bidx = blockIdx.x;
        const uint32_t warpgroup = tid / WarpGroup;
        const uint32_t warp = tid / WarpSize;
        const uint32_t lane = tid % WarpSize;
        
        extern __shared__ __half __align__(1024) smem[];
        __shared__ uint32_t tmem_addr;
        __half* a_smem = smem;
        __half* b_smem = a_smem + Pipeline * kBlockM * kBlockK;
        __half* d_out = b_smem + Pipeline * kBlockN * kBlockK;
        //Pipeline个buffer
        __shared__ uint64_t __align__(8) empty_bar[Pipeline];     //MMA barrier
        __shared__ uint64_t __align__(8) full_bar[Pipeline];     //TMA barrier

        __shared__ uint64_t __align__(8) tmem_empty_bar;
        __shared__ uint64_t __align__(8) tmem_full_bar;

        //总工作量和每个cta的工作量
        const uint32_t m_work = m / kBlockM;
        const uint32_t n_work = n / kBlockN;
        const uint32_t total_work = m_work * n_work;
        const uint32_t cta_work = total_work / CtaNum;


        uint32_t pipe = 0;
        uint32_t next_pipe = (pipe + 1) % Pipeline;
        // 已预取 stage 0。TMA 从 stage 1 等 empty，MMA 从 stage 0 等 full。
        uint32_t empty_phase = 1, full_phase = 0;
        uint32_t tmem_full_phase = 0, tmem_empty_phase = 1;
        if(tid == 0){
            for(int p = 0; p < Pipeline; p++){
                mbar_init(empty_bar[p]);
                mbar_init(full_bar[p]);
            }
            mbar_init(tmem_empty_bar);
            mbar_init(tmem_full_bar);
        }
        __syncthreads();
        
        //三个角色  TMA loader  MMA customer  Epilogue customer
        //因为tcgen05.ld加载TMEM的时候，有线程限制, warp0负责ld 0-31 lane, warp1负责ld 32-64 lane ...
        //所以Epilogue customer必须使用一整个warpgroup
        //故这里定义warpgroup0为Epilogue customer,warpgroup1 warp0 为TMA loader, warp1 MMA customer
        //一共196个线程, 如果要执行setmaxnreg，就必须用256个线程，即使有两个线程空闲
        //PTX 的 setmaxnreg 支持动态调整寄存器分配，但要求同一个 Warpgroup 内的所有 warp 执行相同的 setmaxnreg 指令。

        //先执行TMA
        constexpr uint32_t datasize = kBlockK * (kBlockM + kBlockN) * sizeof(__half); 
        constexpr uint32_t a_tilesize = kBlockK * kBlockM * sizeof(__half); 
        constexpr uint32_t b_tilesize = kBlockK * kBlockN * sizeof(__half);
        const uint32_t tile_num = k / kBlockK;
        uint32_t m_start = (bidx / n_work) * kBlockM;
        uint32_t n_start = (bidx % n_work) * kBlockN;
        
        uint32_t k_start = 0;

        __half* a_addr = addr_off(a_smem, 0, kBlockM), *b_addr = addr_off(b_smem, 0, kBlockN);
        __half* a_next_addr = addr_off(a_smem, 1, kBlockM), *b_next_addr = addr_off(b_smem, 1, kBlockN);

        if(warp == 4 && lane == 0 && bidx < total_work){
            arrive_expect_tx(full_bar[pipe], datasize);
            tma_load(a_addr, full_bar[pipe], &a_tmap, 0, m_start);
            tma_load(b_addr, full_bar[pipe], &b_tmap, 0, n_start);
        }

        //分配TMEM
        
        if(warp == 0){
            tmem_alloc(tmem_addr, kBlockN);
        }

        __syncthreads();
        const uint32_t tmem = tmem_addr;


        for(int task = bidx; task < total_work; task += CtaNum){
            if(warp == 5)
                wait_mbar(tmem_empty_bar, tmem_empty_phase);
            m_start = (task / n_work) * kBlockM;
            n_start = (task % n_work) * kBlockN;
            // k_start = 0;
            for(int loop = 0; loop < tile_num; loop++){
                k_start = (loop + 1) * kBlockK;
                if(warp == 4 && lane == 0 && loop + 1 < tile_num){
                    wait_mbar(empty_bar[next_pipe], empty_phase);
                    arrive_expect_tx(full_bar[next_pipe], datasize);
                    tma_load(a_next_addr, full_bar[next_pipe], &a_tmap, k_start, m_start);
                    tma_load(b_next_addr, full_bar[next_pipe], &b_tmap, k_start, n_start);
                }else if(warp == 4 && lane == 0 && loop + 1 == tile_num && task + CtaNum < total_work){
                    wait_mbar(empty_bar[next_pipe], empty_phase);
                    arrive_expect_tx(full_bar[next_pipe], datasize);
                    tma_load(a_next_addr, full_bar[next_pipe], &a_tmap, 0, (task+CtaNum) / n_work * kBlockM);
                    tma_load(b_next_addr, full_bar[next_pipe], &b_tmap, 0, (task+CtaNum) % n_work * kBlockN);
                }

                fence_proxy();

                if(warp == 5){
                    wait_mbar(full_bar[pipe], full_phase);

                    asm volatile(
                        "tcgen05.fence::after_thread_sync;"
                        ::: "memory"
                    );
                    // warp_sync();
                    if(lane == 0){
                        for(int tile = 0; tile < kBlockK; tile += ktileK){
                            mma_fp16(tmem, make_desc(a_addr + tile), make_desc(b_addr + tile), (tile != 0)||(loop!=0));
                        }
                        mma_commit(empty_bar[pipe]);
                    }
                    warp_sync();
                }

                pipe = next_pipe;
                next_pipe = (pipe + 1) % Pipeline;
                // 各自回到 stage 0 时翻转 phase，跨 task 连续推进。
                full_phase ^= (pipe == 0);
                empty_phase ^= (next_pipe == 0);
                a_addr = a_next_addr;
                b_addr = b_next_addr;
                a_next_addr = addr_off(a_smem, next_pipe, kBlockM);
                b_next_addr = addr_off(b_smem, next_pipe, kBlockN);
            }
            if(warp == 5 && lane == 0)
                mma_commit(tmem_full_bar);
            tmem_empty_phase ^= 1;
            //加载TMEM数据到寄存器
            if(warpgroup == 0){
                uint32_t output[kBlockN];
                uint32_t warp_tmem = tmem + ((warp * 32) << 16);
                wait_mbar(tmem_full_bar, tmem_full_phase);
                asm volatile(
                    "tcgen05.fence::after_thread_sync;\n\t"
                    ::: "memory"
                );
                load_tmem(warp_tmem, output);
                asm volatile(
                    "tcgen05.fence::before_thread_sync;\n\t"
                    ::: "memory"
                );
                asm volatile(
                    "barrier.cta.sync 1, 128;"
                    ::: "memory"
                );
                if(tid == 0)
                    mbar_arrive(tmem_empty_bar);
                //写回smem
                for(int i = 0; i < kBlockN; i++){
                    uint32_t addr = swizzled_128B(tid, i % 64) + 64u * kBlockM * (i / 64u);
                    d_out[addr] = __float2half_rn(__uint_as_float(output[i]));
                }
                fence_proxy();
                
                asm volatile(
                    "barrier.cta.sync 1, 128;"
                    ::: "memory"
                );
                if(tid == 0){
                    tma_store(&d_tmap, n_start, m_start, d_out);
                    tma_store(&d_tmap, n_start + 64, m_start, d_out + 128 * 64);
                    asm volatile(
                        "cp.async.bulk.commit_group;\n\t"
                        "cp.async.bulk.wait_group.read 0;"
                        ::: "memory"
                    );
                }
                // __syncthreads();
                asm volatile(
                    "barrier.cta.sync 1, 128;"
                    ::: "memory"
                );
            }
            tmem_full_phase ^= 1;
        }

        __syncthreads();
        if(warp == 0)
            tmem_dealloc(tmem, kBlockN);
    }
}

cudaError_t launch_gemm_v8(const __half* a, const __half* b, __half* d, int m, int n, int k, cudaStream_t stream = nullptr){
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
    const size_t ESmemSize = kBlockK * (kBlockM + kBlockN) * sizeof(__half) * Pipeline + kBlockM * kBlockN * sizeof(__half);
    const auto status = cudaFuncSetAttribute(
        gemm_v8,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        ESmemSize
    );
    if (status != cudaSuccess) return status;
    const dim3 grid(CtaNum);
    const dim3 block(192);
    gemm_v8<<<grid, block, ESmemSize, stream>>>(a, b, d, m, n, k, a_tensormap, b_tensormap, d_tensormap);
    return cudaGetLastError();
}
