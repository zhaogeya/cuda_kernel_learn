// nvcc -std=c++17 -O3 -arch=sm_90a sm90_ws_pipeline_demo.cu -o sm90_ws_pipeline_demo
//
// Warp-specialized Hopper mainloop: TMA producer + WGMMA consumer, 3 stages.
// Flow follows the "生产者流程 / 消费者流程 / 三个阶段" slides:
//   prologue (fill) -> steady state -> drain
// M=64, N=8, K multiple of 16, BF16 in, FP32 accumulate.
// consumer = warpgroup 0 (threads 0..127), producer = warp 4 (only tid 128 acts).
//
// Simplification: global A/B are pre-packed on the host into the no-swizzle
// K-major core-matrix layout, so the producer can use plain cp.async.bulk.
// A production kernel uses cp.async.bulk.tensor + swizzle instead.

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int M = 64;
constexpr int N = 8;
constexpr int KTile = 16;
constexpr int Stages = 3;
constexpr int Threads = 128 + 32;

constexpr int ATileBytes = M * KTile * 2;   // 2048
constexpr int BTileBytes = N * KTile * 2;   // 256
constexpr int StageBytes = ATileBytes + BTileBytes;

// No swizzle, K-major core-matrix layout. Same formula as wgmma_sparse_gemm_demo.cu:
// byte(r, k) = (r/8)*SBO + (k/8)*LBO + (r%8)*16 + (k%8)*2
constexpr int LboBytes = 128;
constexpr int SboBytes = 256;

static_assert(SboBytes == 2 * LboBytes, "A tile: 2 K-blocks per 8-row group");
static_assert(ATileBytes == 8 * SboBytes, "64 rows -> 8 core-matrix groups");

// ---------------------------------------------------------------- host packing

std::size_t tile_byte_offset(int r, int k) {
    return std::size_t(r / 8) * SboBytes + std::size_t(k / 8) * LboBytes
         + (r % 8) * 16 + (k % 8) * 2;
}

// src: rows x k_total row-major, take columns [kt*KTile, kt*KTile + KTile)
std::vector<std::uint16_t> pack_tile(const std::vector<std::uint16_t>& src, int rows,
                                     int k_total, int kt) {
    std::vector<std::uint16_t> tile(std::size_t(rows) * KTile);
    for (int r = 0; r < rows; ++r) {
        for (int k = 0; k < KTile; ++k) {
            tile[tile_byte_offset(r, k) / 2] = src[std::size_t(r) * k_total + kt * KTile + k];
        }
    }
    return tile;
}

// ---------------------------------------------------------------- PTX helpers

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
    return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(std::uint64_t* bar, std::uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem_u32(bar)), "r"(count));
}

// One arrival + declare bytes the async operation will complete.
__device__ __forceinline__ void mbar_arrive_expect_tx(std::uint64_t* bar, std::uint32_t bytes) {
    std::uint64_t state;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;"
                 : "=l"(state) : "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(std::uint64_t* bar) {
    std::uint64_t state;
    asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];"
                 : "=l"(state) : "r"(smem_u32(bar)) : "memory");
}

// true == requested phase has completed (parity differs from current phase bit).
__device__ __forceinline__ bool mbar_try_wait(std::uint64_t* bar, std::uint32_t parity) {
    std::uint32_t done;
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
        "selp.b32 %0, 1, 0, p;\n\t"
        "}\n"
        : "=r"(done) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    return done != 0;
}

__device__ __forceinline__ void wait_parity(std::uint64_t* bar, std::uint32_t parity) {
    while (!mbar_try_wait(bar, parity)) {
    }
}

// CUTLASS-style: pack the per-stage parities into one register so the compiler
// never spills a phase array to local memory. Bit s holds the parity of stage s.
__device__ __forceinline__ std::uint32_t phase_bit(std::uint32_t bits, int s) {
    return (bits >> s) & 1u;
}

__device__ __forceinline__ void tma_bulk(void* dst, const void* src, std::uint32_t bytes,
                                         std::uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1], %2, [%3];"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ std::uint64_t make_desc(const void* smem) {
    const std::uint64_t addr = smem_u32(smem);
    return ((addr & 0x3ffffull) >> 4)
         | (std::uint64_t(LboBytes / 16) << 16)
         | (std::uint64_t(SboBytes / 16) << 32);
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int Pending>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(Pending) : "memory");
}

// D = A*B + (scale_d ? D : 0), A/B from shared memory descriptors (row-major A,
// column-major B). n8 -> 4 accumulator registers per thread.
__device__ __forceinline__ void wgmma_m64n8k16(float& d0, float& d1, float& d2, float& d3,
                                               std::uint64_t desc_a, std::uint64_t desc_b,
                                               int scale_d) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, %4, 0;\n\t"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16"
        " {%0, %1, %2, %3}, %5, %6, p, 1, 1, 0, 0;\n\t"
        "}\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(scale_d), "l"(desc_a), "l"(desc_b));
}

// ---------------------------------------------------------------- kernel

__global__ void __launch_bounds__(Threads) ws_mainloop(
        const std::uint16_t* __restrict__ packed_a,
        const std::uint16_t* __restrict__ packed_b,
        float* __restrict__ c, int k_tiles) {
    __shared__ __align__(128) std::uint8_t smem[Stages * StageBytes];
    __shared__ __align__(8) std::uint64_t full_bar[Stages];   // producer -> consumer
    __shared__ __align__(8) std::uint64_t empty_bar[Stages];  // consumer -> producer

    const int tid = threadIdx.x;
    if (tid == 0) {
        for (int s = 0; s < Stages; ++s) {
            mbar_init(&full_bar[s], 1);    // only the DMA thread arrives
            mbar_init(&empty_bar[s], 128); // whole consumer warpgroup releases
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (tid >= 128) {
        if (tid == 128) {
            // ---- producer: only this thread touches mbarriers / TMA
            std::uint32_t ph_empty = 0;
            for (int k = 0; k < k_tiles; ++k) {
                const int s = k % Stages;
                if (k >= Stages) {  // buffers start empty: skip the first fill
                    wait_parity(&empty_bar[s], phase_bit(ph_empty, s));
                    ph_empty ^= 1u << s;
                }
                mbar_arrive_expect_tx(&full_bar[s], ATileBytes + BTileBytes);
                tma_bulk(smem + s * StageBytes, packed_a + std::size_t(k) * (ATileBytes / 2),
                         ATileBytes, &full_bar[s]);
                tma_bulk(smem + s * StageBytes + ATileBytes, packed_b + std::size_t(k) * (BTileBytes / 2),
                         BTileBytes, &full_bar[s]);
            }
            // drain: consumers still read the last Stages buffers, do not exit yet
            const int start = k_tiles > Stages ? k_tiles - Stages : 0;
            for (int k = start; k < k_tiles; ++k) {
                const int s = k % Stages;
                wait_parity(&empty_bar[s], phase_bit(ph_empty, s));
                ph_empty ^= 1u << s;
            }
        }
        return;  // other producer threads have nothing to do
    }

    // ---- consumer warpgroup (all 128 threads, .aligned instructions require it)
    std::uint32_t ph_full = 0;  // per-thread register: bit s = parity of stage s
    int k_release = 0;          // next k-tile whose buffer may go back to producer
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

    for (int k_consume = 0; k_consume < k_tiles; ++k_consume) {
        const int s = k_consume % Stages;
        const std::uint64_t desc_a = make_desc(smem + s * StageBytes);
        const std::uint64_t desc_b = make_desc(smem + s * StageBytes + ATileBytes);

        wait_parity(&full_bar[s], phase_bit(ph_full, s));  // 1. wait for data
        ph_full ^= 1u << s;

        wgmma_fence();                                     // 2. issue WGMMA group
        wgmma_m64n8k16(d0, d1, d2, d3, desc_a, desc_b, k_consume != 0);
        wgmma_commit();

        if (k_consume >= Stages - 1) {                     // 3. steady state: retire oldest
            wgmma_wait<Stages - 1>();                      //    at most Stages-1 groups in flight
            mbar_arrive(&empty_bar[k_release % Stages]);
            ++k_release;
        }
    }

    wgmma_wait<0>();
    for (int k = k_release; k < k_tiles; ++k) {  // drain: hand back the rest
        mbar_arrive(&empty_bar[k % Stages]);
    }

    const int row = 16 * (tid / 32) + (tid % 32) / 4;
    const int col = 2 * (tid % 4);
    c[row * N + col] = d0;
    c[row * N + col + 1] = d1;
    c[(row + 8) * N + col] = d2;
    c[(row + 8) * N + col + 1] = d3;
}

// ---------------------------------------------------------------- host

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        std::exit(EXIT_FAILURE);
    }
}

std::uint16_t bf16_bits(float v) {
    __nv_bfloat16 b = __float2bfloat16_rn(v);
    std::uint16_t bits;
    std::memcpy(&bits, &b, sizeof(bits));
    return bits;
}

}  // namespace

int main() {
    constexpr int K = 64;
    const int k_tiles = K / KTile;
    std::vector<std::uint16_t> a(M * K), b(K * N);
    std::vector<float> ref(M * N, 0.f), got(M * N, 0.f);

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) a[m * K + k] = bf16_bits(float((m * 3 + k * 5) % 7 - 3));
    }
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) b[k * N + n] = bf16_bits(float((k * 2 + n * 3) % 5 - 2));
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.f;
            for (int k = 0; k < K; ++k) {
                acc += float((m * 3 + k * 5) % 7 - 3) * float((k * 2 + n * 3) % 5 - 2);
            }
            ref[m * N + n] = acc;
        }
    }

    std::vector<std::uint16_t> packed_a(std::size_t(k_tiles) * ATileBytes / 2);
    std::vector<std::uint16_t> packed_b(std::size_t(k_tiles) * BTileBytes / 2);
    for (int kt = 0; kt < k_tiles; ++kt) {
        auto ta = pack_tile(a, M, K, kt);
        auto tb = pack_tile(b, N, K, kt);
        std::copy(ta.begin(), ta.end(), packed_a.begin() + std::size_t(kt) * (ATileBytes / 2));
        std::copy(tb.begin(), tb.end(), packed_b.begin() + std::size_t(kt) * (BTileBytes / 2));
    }

    int device = 0;
    cudaDeviceProp props{};
    check(cudaGetDevice(&device), "cudaGetDevice");
    check(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
    if (props.major != 9 || props.minor != 0) {
        std::fprintf(stderr, "requires sm_90a, found %s\n", props.name);
        return EXIT_FAILURE;
    }

    std::uint16_t *da = nullptr, *db = nullptr;
    float* dc = nullptr;
    check(cudaMalloc(&da, packed_a.size() * sizeof(std::uint16_t)), "cudaMalloc A");
    check(cudaMalloc(&db, packed_b.size() * sizeof(std::uint16_t)), "cudaMalloc B");
    check(cudaMalloc(&dc, M * N * sizeof(float)), "cudaMalloc C");
    check(cudaMemcpy(da, packed_a.data(), packed_a.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice), "memcpy A");
    check(cudaMemcpy(db, packed_b.data(), packed_b.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice), "memcpy B");

    ws_mainloop<<<1, Threads>>>(da, db, dc, k_tiles);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    check(cudaMemcpy(got.data(), dc, M * N * sizeof(float), cudaMemcpyDeviceToHost), "memcpy C");

    int bad = 0;
    for (int i = 0; i < M * N; ++i) {
        if (got[i] != ref[i] && ++bad <= 8) {
            std::fprintf(stderr, "m=%d n=%d: got %g want %g\n", i / N, i % N, got[i], ref[i]);
        }
    }
    std::printf("%s: %d/%d exact\n", bad ? "FAIL" : "PASS", M * N - bad, M * N);

    cudaFree(dc);
    cudaFree(db);
    cudaFree(da);
    return bad ? EXIT_FAILURE : EXIT_SUCCESS;
}
