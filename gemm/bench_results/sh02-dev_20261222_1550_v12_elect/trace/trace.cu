#define V12_TRACE_CTA 0
#define V12_TRACE_MAX_K 4096
#define V12_TRACE_CAPACITY 1364
#include "events.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <cstddef>
#include <cstdint>

//减少同warp内的分支和重新汇合以及warp同步
//减少重复计算，make_desc可以放在外面计算基地址,后面直接偏移就行
//使用Uniform Register，减少通用寄存器到UR寄存器的搬运
//是的，UR（Uniform Register）由编译器后端 ptxas 自动分配，CUDA C++ 和 Inline PTX 都没有公开的接口可以强制指定某个变量使用 UR。
//所以需要同一个warp内不使用分支，而是定义相同的寄存器数据，编译器就会分配UR。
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
    constexpr uint32_t Pipeline = 4;
    constexpr uint32_t CtaNum = 148;
    constexpr uint32_t Tm_Pipeline = 2;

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

    __device__ __forceinline__ bool elect_one_sync(){
        uint32_t pred = 0;
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "elect.sync _|p, 0xffffffff;\n\t"
            "@p mov.u32 %0, 1;\n\t"
            "}"
            : "+r"(pred)
        );
        return pred;
    }

    __global__ void gemm_v12_trace(const __half* a, const __half* b, __half* d, uint32_t m, uint32_t n, uint32_t k, const __grid_constant__ CUtensorMap a_tmap, const __grid_constant__ CUtensorMap b_tmap, const __grid_constant__ CUtensorMap d_tmap){
        const uint32_t tid = threadIdx.x;
        const uint32_t bidx = blockIdx.x;
        const uint32_t warpgroup = tid / WarpGroup;
        const uint32_t warp = tid / WarpSize;
        const uint32_t lane = tid % WarpSize;
        using VKind = v12trace::Kind;
        v12trace::Recorder trace{bidx == v12trace::cta && (warp < 4 ? lane == 0 : elect_one_sync()), int(warp), 0};

        extern __shared__ __half __align__(1024) smem[];
        __shared__ uint32_t tmem_addr;
        __half* a_smem = smem;
        __half* b_smem = a_smem + Pipeline * kBlockM * kBlockK;
        __half* d_out = b_smem + Pipeline * kBlockN * kBlockK;
        //Pipeline个buffer
        __shared__ uint64_t __align__(8) empty_bar[Pipeline];     //MMA barrier
        __shared__ uint64_t __align__(8) full_bar[Pipeline];     //TMA barrier

        __shared__ uint64_t __align__(8) tmem_empty_bar[Tm_Pipeline];
        __shared__ uint64_t __align__(8) tmem_full_bar[Tm_Pipeline];

        const uint32_t n_work = n / kBlockN;
        const uint32_t total_work = (m / kBlockM) * n_work;
        const uint32_t tile_num = k / kBlockK;
        constexpr uint32_t datasize = kBlockK * (kBlockM + kBlockN) * sizeof(__half);

        const auto t_init = trace.tick();
        if(tid == 0){
            #pragma unroll
            for(int p = 0; p < Pipeline; ++p){
                mbar_init(empty_bar[p]);
                mbar_init(full_bar[p]);
            }
            #pragma unroll
            for(int p = 0; p < Tm_Pipeline; p++){
                mbar_init(tmem_empty_bar[p]);
                mbar_init(tmem_full_bar[p]);
            }
            fence_proxy();
        trace.emit(VKind::init, t_init, trace.tick());
        }
        const auto t_init_sync = trace.tick();
        __syncthreads();
        trace.emit(VKind::init_sync, t_init_sync, trace.tick());

        // 保留 v8 的首块预取，与 warp 0 分配 TMEM 并行。
        if(warp == 4 && elect_one_sync() && bidx < total_work){
            const auto t_prefetch = trace.tick();
            arrive_expect_tx(full_bar[0], datasize);
            tma_load(a_smem, full_bar[0], &a_tmap, 0, (bidx / n_work) * kBlockM);
            tma_load(b_smem, full_bar[0], &b_tmap, 0, (bidx % n_work) * kBlockN);
            trace.emit(VKind::prefetch, t_prefetch, trace.tick(), bidx, 0, 0);
        }
        if(warp == 0){
            const auto t_alloc = trace.tick();
            tmem_alloc(tmem_addr, kBlockN * Tm_Pipeline);
            trace.emit(VKind::alloc, t_alloc, trace.tick());
        }
        const auto t_ready_sync = trace.tick();
        __syncthreads();
        trace.emit(VKind::ready_sync, t_ready_sync, trace.tick());
        const uint32_t tmem = tmem_addr;

        if(warp == 4){
            // TMA 从 stage 1 继续。只跳过本 CTA 已预取的第一个 K tile。
            uint32_t pipe = 1, empty_phase = 1;
            #pragma unroll
            for(uint32_t task = bidx; task < total_work; task += CtaNum){
                const uint32_t m_start = (task / n_work) * kBlockM;
                const uint32_t n_start = (task % n_work) * kBlockN;
                #pragma unroll
                for(uint32_t loop = (task == bidx ? 1u : 0u); loop < tile_num; ++loop){
                    const uint32_t k_start = loop * kBlockK;
                    const auto t0 = trace.tick();
                    wait_mbar(empty_bar[pipe], empty_phase);
                    const auto t1 = trace.tick();
                    if(elect_one_sync()){
                        arrive_expect_tx(full_bar[pipe], datasize);
                        tma_load(addr_off(a_smem, pipe, kBlockM), full_bar[pipe], &a_tmap, k_start, m_start);
                        tma_load(addr_off(b_smem, pipe, kBlockN), full_bar[pipe], &b_tmap, k_start, n_start);
                    }
                    const auto t2 = trace.tick();
                    trace.emit(VKind::wait_empty, t0, t1, task, loop, pipe, -1, empty_phase);
                    trace.emit(VKind::issue_tma, t1, t2, task, loop, pipe);
                    pipe = (pipe + 1) % Pipeline;
                    empty_phase ^= (pipe == 0);
                }
            }
        }else if(warp == 5){
            // MMA 按 K tile 消费 SMEM，跨 task 保留 stage 和 phase。
            uint32_t pipe = 0, full_phase = 0;
            uint32_t tmem_pipe = 0;
            uint32_t tmem_empty_phase = 1;
            #pragma unroll
            for(uint32_t task = bidx; task < total_work; task += CtaNum){
                const uint32_t mma_tmem = tmem + kBlockN * tmem_pipe;
                const auto t_wait_tmem_empty = trace.tick();
                wait_mbar(tmem_empty_bar[tmem_pipe], tmem_empty_phase);
                trace.emit(VKind::wait_tmem_empty, t_wait_tmem_empty, trace.tick(), task, -1, -1, tmem_pipe, tmem_empty_phase);
                uint32_t elected = elect_one_sync();
                #pragma unroll
                for(uint32_t loop = 0; loop < tile_num; ++loop){
                    const auto t0 = trace.tick();
                    wait_mbar(full_bar[pipe], full_phase);
                    const auto t1 = trace.tick();
                    v12trace::Tick t2 = 0, t3 = 0;
                    asm volatile(
                        "tcgen05.fence::after_thread_sync;"
                        ::: "memory"
                    );
                    __half* a_addr = addr_off(a_smem, pipe, kBlockM);
                    __half* b_addr = addr_off(b_smem, pipe, kBlockN);
                    uint64_t a_desc = make_desc(a_addr);
                    uint64_t b_desc = make_desc(b_addr);
                    if(elected){
                        #pragma unroll
                        for(int tile = 0; tile < kBlockK; tile += ktileK){
                            uint32_t offset = tile >> 3;
                            mma_fp16(mma_tmem, a_desc + offset, b_desc + offset, (tile != 0) || (loop != 0));
                        }
                        t2 = trace.tick();
                        mma_commit(empty_bar[pipe]);
                        t3 = trace.tick();
                    }
                    // warp_sync();
                    trace.emit(VKind::wait_full, t0, t1, task, loop, pipe, tmem_pipe, full_phase);
                    trace.emit(VKind::issue_mma, t1, t2, task, loop, pipe, tmem_pipe);
                    trace.emit(VKind::commit_empty, t2, t3, task, loop, pipe, tmem_pipe);
                    pipe = (pipe + 1) % Pipeline;
                    full_phase ^= (pipe == 0);
                }
                const auto t_commit_tmem_full = trace.tick();
                if(elected)
                    mma_commit(tmem_full_bar[tmem_pipe]);
                trace.emit(VKind::commit_tmem_full, t_commit_tmem_full, trace.tick(), task, -1, -1, tmem_pipe);
                tmem_pipe = (tmem_pipe + 1) % Tm_Pipeline;
                tmem_empty_phase ^= (tmem_pipe == 0);
            }
        }else if(warpgroup == 0){
            // Warp 0–3 每个 task 只读一次 TMEM，不参与 K 循环。
            // const uint32_t warp_tmem = tmem + ((warp * WarpSize) << 16);
            uint32_t tmem_full_phase = 0;
            uint32_t tmem_pipe = 0;
            #pragma unroll
            for(uint32_t task = bidx; task < total_work; task += CtaNum){
                const uint32_t warp_tmem = tmem + ((warp * WarpSize) << 16) + tmem_pipe * kBlockN;
                const uint32_t m_start = (task / n_work) * kBlockM;
                const uint32_t n_start = (task % n_work) * kBlockN;
                uint32_t output[kBlockN];
                const auto t0 = trace.tick();
                wait_mbar(tmem_full_bar[tmem_pipe], tmem_full_phase);
                const auto t1 = trace.tick();
                asm volatile(
                    "tcgen05.fence::after_thread_sync;\n\t"
                    ::: "memory"
                );
                load_tmem(warp_tmem, output);
                const auto t2 = trace.tick();
                asm volatile(
                    "tcgen05.fence::before_thread_sync;\n\t"
                    ::: "memory"
                );
                asm volatile(
                    "barrier.cta.sync 1, 128;"
                    ::: "memory"
                );
                if(tid == 0)
                    mbar_arrive(tmem_empty_bar[tmem_pipe]);
                const auto t3 = trace.tick();
                trace.emit(VKind::wait_tmem_full, t0, t1, task, -1, -1, tmem_pipe, tmem_full_phase);
                trace.emit(VKind::load_tmem, t1, t2, task, -1, -1, tmem_pipe);
                trace.emit(VKind::release_tmem, t2, t3, task, -1, -1, tmem_pipe);
                //写回smem
                const auto t4 = trace.tick();
                #pragma unroll
                for(int i = 0; i < kBlockN; i += 8){
                    uint32_t addr = swizzled_128B(tid, i % 64) + 64u * kBlockM * (i / 64u);
                    uint32_t val[4];
                    //  = __float2half_rn(__uint_as_float(output[i]));
                    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(d_out + addr));
                    #pragma unroll
                    for(int j = 0; j< 4; j++){
                        asm volatile(
                            "cvt.rn.f16x2.f32 %0, %1, %2;"
                            : "=r"(val[j]) : "f"(__uint_as_float(output[i + j * 2 + 1])),
                            "f"(__uint_as_float(output[i + j * 2])) : "memory"
                        );
                    }
                    asm volatile(
                        "st.shared.v4.b32 [%0], {%1, %2, %3, %4};"
                        :: "r"(smem_addr), "r"(val[0]), "r"(val[1]),
                        "r"(val[2]), "r"(val[3]) : "memory"
                    );
                }
                fence_proxy();
                const auto t5 = trace.tick();

                asm volatile(
                    "barrier.cta.sync 1, 128;"
                    ::: "memory"
                );
                const auto t6 = trace.tick();
                trace.emit(VKind::convert_smem, t4, t5, task, -1, -1, tmem_pipe);
                trace.emit(VKind::smem_sync, t5, t6, task, -1, -1, tmem_pipe);
                if(tid == 0){
                    const auto t7 = trace.tick();
                    tma_store(&d_tmap, n_start, m_start, d_out);
                    tma_store(&d_tmap, n_start + 64, m_start, d_out + 128 * 64);
                    asm volatile(
                        "cp.async.bulk.commit_group;\n\t"
                        ::: "memory"
                    );
                    const auto t8 = trace.tick();
                    asm volatile(
                        "cp.async.bulk.wait_group.read 0;"
                        ::: "memory"
                    );
                    const auto t9 = trace.tick();
                    trace.emit(VKind::issue_store, t7, t8, task, -1, -1, tmem_pipe);
                    trace.emit(VKind::wait_group_read, t8, t9, task, -1, -1, tmem_pipe);
                }
                const auto t_store_sync = trace.tick();
                asm volatile(
                    "barrier.cta.sync 1, 128;"
                    ::: "memory"
                );
                trace.emit(VKind::store_sync, t_store_sync, trace.tick(), task, -1, -1, tmem_pipe);
                tmem_pipe = (tmem_pipe + 1) % Tm_Pipeline;
                tmem_full_phase ^= (tmem_pipe == 0);
            }
        }

        const auto t_final_sync = trace.tick();
        __syncthreads();
        trace.emit(VKind::final_sync, t_final_sync, trace.tick());
        if (warp == 0) {
            const auto t_dealloc = trace.tick();

            tmem_dealloc(tmem, kBlockN * Tm_Pipeline);
            trace.emit(VKind::dealloc, t_dealloc, trace.tick());
        }
        trace.finish();
    }
}

cudaError_t launch_candidate(const __half* a, const __half* b, __half* d, int m, int n, int k, cudaStream_t stream = nullptr){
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
        gemm_v12_trace,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        ESmemSize
    );
    if (status != cudaSuccess) return status;
    const dim3 grid(CtaNum);
    const dim3 block(192);
    gemm_v12_trace<<<grid, block, ESmemSize, stream>>>(a, b, d, m, n, k, a_tensormap, b_tensormap, d_tensormap);
    return cudaGetLastError();
}
// Compiled once, then linked separately with each gemm_vN.cu by bench_gemm.py.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "cutlass/cutlass.h"
#include "cutlass/version.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

cudaError_t launch_candidate(const __half*, const __half*, __half*, int, int, int, cudaStream_t);

namespace {
void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(status));
        std::exit(1);
    }
}
void check(cutlass::Status status, const char* call) {
    if (status != cutlass::Status::kSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, cutlass::cutlassGetStatusString(status));
        std::exit(1);
    }
}
#define CHECK(call) check((call), #call)

// SM100 1-SM Tensor Core GEMM. B[N,K] row-major is B[K,N] column-major.
using F16 = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm100;
using Op = cutlass::arch::OpClassTensorOp;
using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using Epilogue = cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Op, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, void, Row, 8, F16, Row, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop = cutlass::gemm::collective::CollectiveBuilder<
    Arch, Op, F16, Row, 8, F16, Col, 8, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<
    cute::Shape<int, int, int, int>, Mainloop, Epilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

// Distinct, deterministic matrices. Dyadic inputs keep the FP32 sums exact
// for the benchmark sizes and allow comparing the entire FP16 output.
__global__ void fill(__half* data, size_t size, unsigned seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size;
         i += blockDim.x * gridDim.x) {
        unsigned x = static_cast<unsigned>(i) + seed;
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        x ^= x >> 16;
        data[i] = __float2half_rn((int(x % 17) - 8) * 0.125f);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    const int m = 4096, n = 4096, k = std::atoi(argv[1]);
    if (k < 64 || k > V12_TRACE_MAX_K || k % 64) return 1;
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("GPU %s, SM %d.%d, CUTLASS %d.%d.%d\n", prop.name, prop.major, prop.minor,
                CUTLASS_MAJOR, CUTLASS_MINOR, CUTLASS_PATCH);
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const size_t mk = size_t(m) * k, nk = size_t(n) * k, mn = size_t(m) * n;
    __half *a, *b, *d, *ref;
    CHECK(cudaMalloc(&a, mk * sizeof(__half)));
    CHECK(cudaMalloc(&b, nk * sizeof(__half)));
    CHECK(cudaMalloc(&d, mn * sizeof(__half)));
    CHECK(cudaMalloc(&ref, mn * sizeof(__half)));
    fill<<<1024, 256, 0, stream>>>(a, mk, 12345);
    fill<<<1024, 256, 0, stream>>>(b, nk, 0xacf12783u);
    CHECK(cudaGetLastError());
    CHECK(cudaMemsetAsync(d, 0xff, mn * sizeof(__half), stream));
    CHECK(cudaMemsetAsync(ref, 0xff, mn * sizeof(__half), stream));

    auto sa = cutlass::make_cute_packed_stride(Kernel::StrideA{}, {m, k, 1});
    auto sb = cutlass::make_cute_packed_stride(Kernel::StrideB{}, {n, k, 1});
    auto sc = cutlass::make_cute_packed_stride(Kernel::StrideC{}, {m, n, 1});
    auto sd = cutlass::make_cute_packed_stride(Kernel::StrideD{}, {m, n, 1});
    Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k, 1},
        {reinterpret_cast<F16*>(a), sa, reinterpret_cast<F16*>(b), sb},
        {{1.0f, 0.0f}, nullptr, sc, reinterpret_cast<F16*>(ref), sd}};
    Gemm gemm;
    CHECK(gemm.can_implement(args));
    void* workspace = nullptr;
    size_t bytes = Gemm::get_workspace_size(args);
    if (bytes) CHECK(cudaMalloc(&workspace, bytes));
    CHECK(gemm.initialize(args, workspace, stream));
    CHECK(gemm.run(stream));
    for (int i = 0; i < 10; ++i)
        CHECK(launch_candidate(a, b, d, m, n, k, stream));
    CHECK(cudaMemsetAsync(d, 0xff, mn * sizeof(__half), stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(launch_candidate(a, b, d, m, n, k, stream));
    CHECK(cudaStreamSynchronize(stream));

    std::vector<__half> actual(mn), expected(mn);
    CHECK(cudaMemcpy(actual.data(), d, mn * sizeof(__half), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(expected.data(), ref, mn * sizeof(__half), cudaMemcpyDeviceToHost));
    size_t mismatches = 0;
    for (size_t i = 0; i < mn; ++i) {
        float x = __half2float(actual[i]), y = __half2float(expected[i]);
        if (!std::isfinite(x) || x != y) {
            if (!mismatches)
                std::fprintf(stderr, "D[%zu,%zu] = %g, CUTLASS = %g\n", i / n, i % n, x, y);
            ++mismatches;
        }
    }
    if (workspace) CHECK(cudaFree(workspace));
    CHECK(cudaFree(ref));
    CHECK(cudaFree(d));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
    CHECK(cudaStreamDestroy(stream));
    std::printf("K=%d mismatches=%zu\n", k, mismatches);
    if (mismatches) return 2;
    v12trace::dump(argv[3], std::atoi(argv[2]), m, n, k);
    return 0;
}
