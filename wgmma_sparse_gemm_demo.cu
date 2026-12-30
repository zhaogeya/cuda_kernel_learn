// nvcc -std=c++17 -O2 -arch=sm_90a wgmma_sparse_gemm_demo.cu -o wgmma_sparse_gemm_demo
// clang++ -x c++ -std=c++17 -O2 wgmma_sparse_gemm_demo.cu -o wgmma_sparse_layout_check
#include <type_traits>

#define WGMMA_PACK_LIBRARY
#include "wgmma_sparse_bf16_pack.cu"
#include "wgmma_sparse_tf32_fp8_pack.cu"
#undef WGMMA_PACK_LIBRARY

namespace {

using Word = std::uint32_t;
constexpr int M = 64;
constexpr int N = 8;
constexpr int Threads = 128;

struct Bf16 {
    using Bits = bf16_pack::Bf16Bits;
    using Packed = bf16_pack::PackedTile;
    static constexpr int K = 32;
    static constexpr int Width = 4;
    static constexpr int GroupsPerReg = 1;
};
struct Tf32 : tf32_fp8_pack::Tf32 {
    using Packed = tf32_fp8_pack::PackedTile<tf32_fp8_pack::Tf32>;
};
struct Fp8 : tf32_fp8_pack::Fp8 {
    using Packed = tf32_fp8_pack::PackedTile<tf32_fp8_pack::Fp8>;
};

// All fixture values are exact in every tested format and in FP32.
template<class Format>
typename Format::Bits encode(int value) {
    const int magnitude = value < 0 ? -value : value;
    constexpr Word fp32[] = {0, 0x3f800000, 0x40000000, 0x40400000, 0x40800000};
    constexpr Word e4m3[] = {0, 0x38, 0x40, 0x44, 0x48};
    const Word sign = value < 0 ? 0x80000000u : 0;
    if constexpr (std::is_same_v<Format, Tf32>) return fp32[magnitude] | sign;
    if constexpr (std::is_same_v<Format, Bf16>) return (fp32[magnitude] | sign) >> 16;
    return e4m3[magnitude] | (sign >> 24);
}

// K-major, no swizzle. Each slab stores 16 bytes of K per column.
// Pad the physical tile to 16 columns to use PTX's interleaved layout directly.
constexpr int SliceBytes = 16;
constexpr int PhysicalCols = 16;
constexpr int LboBytes = PhysicalCols * SliceBytes;
constexpr int SboBytes = 8 * SliceBytes;

#ifdef __CUDACC__
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

template<class Bits>
HOST_DEVICE constexpr int b_offset(int k, int n) {
    constexpr int slice = SliceBytes / sizeof(Bits);
    const int byte_offset = k / slice * LboBytes + n / 8 * SboBytes + n % 8 * SliceBytes;
    return byte_offset / sizeof(Bits) + k % slice;
}

template<int K>
HOST_DEVICE float dense_at(const float* a, const float* b, int row, int col) {
    float sum = 0;
    for (int k = 0; k < K; ++k) sum += a[row * K + k] * b[k * N + col];
    return sum;
}

#undef HOST_DEVICE

#ifdef __CUDACC__

template<class T>
T* device_buffer(std::size_t count) {
    T* ptr;
    bf16_pack::check_cuda(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

template<class T, std::size_t Size>
T* copy_to_device(const std::array<T, Size>& src) {
    T* ptr = device_buffer<T>(Size);
    bf16_pack::check_cuda(cudaMemcpy(ptr, src.data(), Size * sizeof(T), cudaMemcpyHostToDevice));
    return ptr;
}

template<class Format>
__device__ __forceinline__ void sparse_mma(float (&d)[4], const Word (&a)[4],
                                           unsigned long long b, Word meta) {
    // Keep the async instruction and its wait in the same asm block.
    // The immediate 0 after %9 is sp-sel. The false predicate sets scale-d=0.
#define ISSUE_WGMMA(opcode, suffix)                                                \
    asm volatile(                                                                  \
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %10, 0;\n\t"                          \
        "wgmma.fence.sync.aligned;\n\t"                                             \
        opcode " {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, %9, 0, p, 1, 1" suffix   \
        ";\n\twgmma.commit_group.sync.aligned;\n\t"                                  \
        "wgmma.wait_group.sync.aligned 0;\n\t}"                                      \
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])                            \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(meta), "r"(0)    \
        : "memory")

    if constexpr (std::is_same_v<Format, Bf16>) {
        ISSUE_WGMMA("wgmma.mma_async.sp.sync.aligned.m64n8k32.f32.bf16.bf16", ", 0");
    } else if constexpr (std::is_same_v<Format, Tf32>) {
        ISSUE_WGMMA("wgmma.mma_async.sp.sync.aligned.m64n8k16.f32.tf32.tf32", "");
    } else {
        ISSUE_WGMMA("wgmma.mma_async.sp.sync.aligned.m64n8k64.f32.e4m3.e4m3", "");
    }
#undef ISSUE_WGMMA
}

template<class Format>
__global__ void sparse_gemm(const typename Format::Packed* packed,
                            const typename Format::Bits* b, float* result) {
    using Bits = typename Format::Bits;
    constexpr int K = Format::K;
    __shared__ __align__(16) Bits b_smem[PhysicalCols * K];
    const int tid = threadIdx.x;
    const int tile = blockIdx.x;
    for (int i = tid; i < PhysicalCols * K; i += Threads) {
        const int k = i / PhysicalCols;
        const int n = i % PhysicalCols;
        b_smem[b_offset<Bits>(k, n)] = n < N ? b[tile * K * N + k * N + n] : Bits(0);
    }
    // Publish each thread's generic-proxy shared writes, then rendezvous.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    const auto smem_addr = __cvta_generic_to_shared(b_smem);
    const auto b_desc = ((smem_addr & 0x3ffffull) >> 4)
                      | (static_cast<unsigned long long>(LboBytes / 16) << 16)
                      | (static_cast<unsigned long long>(SboBytes / 16) << 32);
    float d[4] = {};
    sparse_mma<Format>(d, packed->a_regs[tid], b_desc, packed->sp_meta[tid]);

    const int row = 16 * (tid / 32) + (tid % 32) / 4;
    const int col = 2 * (tid % 4);
    float* out = result + tile * M * N;
    out[row * N + col] = d[0];
    out[row * N + col + 1] = d[1];
    out[(row + 8) * N + col] = d[2];
    out[(row + 8) * N + col + 1] = d[3];
}

template<int K>
__global__ void dense_gemm(const float* a, const float* b, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int tile = i / (M * N);
    const int row = (i % (M * N)) / N;
    out[i] = dense_at<K>(a, b + tile * K * N, row, i % N);
}

#else

template<class Format>
float decode_fixture(typename Format::Bits bits) {
    for (int value = -4; value <= 4; ++value) {
        if (bits == encode<Format>(value)) return float(value);
    }
    std::fprintf(stderr, "Unexpected test operand: 0x%x\n", unsigned(bits));
    std::exit(EXIT_FAILURE);
}

template<class Format>
void pack_on_cpu(const typename Format::Bits* a, typename Format::Packed& packed) {
    if constexpr (std::is_same_v<Format, Bf16>) {
        Word lane_codes[Threads];
        for (int i = 0; i < Threads; ++i) lane_codes[i] = bf16_pack::pack_a_lane(a, packed, i);
        for (int i = 0; i < Threads; ++i) packed.sp_meta[i] = bf16_pack::gather_sp_meta(lane_codes, i);
    } else {
        using Base = std::conditional_t<std::is_same_v<Format, Tf32>,
                                        tf32_fp8_pack::Tf32, tf32_fp8_pack::Fp8>;
        tf32_fp8_pack::run_pack<Base>(a, packed);
    }
}

// Independently reconstruct A from the lane registers and metadata only.
template<class Format>
void unpack_for_layout_check(const typename Format::Packed& packed, float* a) {
    using Bits = typename Format::Bits;
    constexpr int keep = Format::Width / 2;
    constexpr int bits_per_value = 8 * sizeof(Bits);
    for (int r = 0; r < M; ++r) {
        const int lane_base = 32 * (r / 16) + 4 * (r % 8);
        const int half = (r / 8) % 2;
        for (int g = 0; g < Format::K / Format::Width; ++g) {
            constexpr bool fp8 = std::is_same_v<Format, Fp8>;
            const int meta_lane = lane_base + (fp8 ? half + 2 * (g / 8) : g / 4);
            const int shift = fp8 ? 4 * (g % 8) : 16 * half + 4 * (g % 4);
            const Word code = (packed.sp_meta[meta_lane] >> shift) & 0xfu;
            const int groups = Format::GroupsPerReg;
            const int lane = lane_base + (g / groups) % 4;
            const int reg = half + 2 * (g / (4 * groups));
            for (int j = 0; j < keep; ++j) {
                const int pos = Format::Width == 2 ? int(code == 0xe) : (code >> (2 * j)) & 3u;
                const Bits raw = Bits(packed.a_regs[lane][reg] >> (bits_per_value * (keep * (g % groups) + j)));
                a[r * Format::K + Format::Width * g + pos] = decode_fixture<Format>(raw);
            }
        }
    }
}

#endif

template<class Format>
bool run_case(const char* name) {
    using Bits = typename Format::Bits;
    using Packed = typename Format::Packed;
    constexpr int K = Format::K;
    constexpr int Tiles = 1 + K / N;
    constexpr int Outputs = Tiles * M * N;
    constexpr unsigned masks[] = {0x3, 0x5, 0x9, 0x6, 0xa, 0xc};
    std::array<Bits, M * K> a{};
    std::array<Bits, Tiles * K * N> b{};
    std::array<float, M * K> dense_a{};
    std::array<float, Tiles * K * N> dense_b{};
    std::array<float, Outputs> actual{}, expected{};
    Packed packed{};

    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < K / Format::Width; ++g) {
            const int pattern = r + r / 8 + g + g / 4;
            const unsigned mask = Format::Width == 2 ? 1u << (pattern % 2) : masks[pattern % 6];
            for (int p = 0; p < Format::Width; ++p) {
                if (((mask >> p) & 1u) == 0) continue;
                const int index = r * K + g * Format::Width + p;
                const int value = 1 + (r * 5 + g * 3 + p + r / 4 + g / 4) % 4;
                const int signed_value = (r + g + p) % 2 ? -value : value;
                a[index] = encode<Format>(signed_value);
                dense_a[index] = float(signed_value);
            }
        }
    }
    for (int tile = 0; tile < Tiles; ++tile) {
        for (int k = 0; k < K; ++k) {
            for (int n = 0; n < N; ++n) {
                const int index = (tile * K + k) * N + n;
                const int value = tile == 0 ? (k * 17 + n * 11 + k / 3 + k * n) % 9 - 4
                                            : int(k == (tile - 1) * N + n);
                b[index] = encode<Format>(value);
                dense_b[index] = float(value);
            }
        }
    }

#ifdef __CUDACC__
    using bf16_pack::check_cuda;
    auto* a_dev = copy_to_device(a);
    auto* packed_dev = device_buffer<Packed>(1);
    if constexpr (std::is_same_v<Format, Bf16>) {
        bf16_pack::pack_tile<<<1, Threads>>>(a_dev, packed_dev);
    } else {
        using Base = std::conditional_t<std::is_same_v<Format, Tf32>,
                                        tf32_fp8_pack::Tf32, tf32_fp8_pack::Fp8>;
        tf32_fp8_pack::pack_tile<Base><<<1, Threads>>>(a_dev, packed_dev);
    }
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(&packed, packed_dev, sizeof(Packed), cudaMemcpyDeviceToHost));
#else
    pack_on_cpu<Format>(a.data(), packed);
#endif
    for (bool invalid : packed.invalid) {
        if (invalid) {
            std::fprintf(stderr, "%s: invalid sparse input\n", name);
            std::exit(EXIT_FAILURE);
        }
    }

#ifdef __CUDACC__
    auto* b_dev = copy_to_device(b);
    auto* da_dev = copy_to_device(dense_a);
    auto* db_dev = copy_to_device(dense_b);
    auto* sparse_dev = device_buffer<float>(Outputs);
    auto* dense_dev = device_buffer<float>(Outputs);
    sparse_gemm<Format><<<Tiles, Threads>>>(packed_dev, b_dev, sparse_dev);
    check_cuda(cudaGetLastError());
    dense_gemm<K><<<Outputs / Threads, Threads>>>(da_dev, db_dev, dense_dev);
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(actual.data(), sparse_dev, sizeof(float) * Outputs, cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(expected.data(), dense_dev, sizeof(float) * Outputs, cudaMemcpyDeviceToHost));
    check_cuda(cudaFree(dense_dev));
    check_cuda(cudaFree(sparse_dev));
    check_cuda(cudaFree(db_dev));
    check_cuda(cudaFree(da_dev));
    check_cuda(cudaFree(b_dev));
    check_cuda(cudaFree(packed_dev));
    check_cuda(cudaFree(a_dev));
#else
    std::array<float, M * K> reconstructed{};
    unpack_for_layout_check<Format>(packed, reconstructed.data());
    for (int tile = 0; tile < Tiles; ++tile) {
        std::array<Bits, PhysicalCols * K> b_physical{};
        std::array<float, K * N> reconstructed_b{};
        for (int k = 0; k < K; ++k) {
            for (int col = 0; col < N; ++col) {
                b_physical[b_offset<Bits>(k, col)] = b[(tile * K + k) * N + col];
            }
        }
        constexpr int slice = SliceBytes / sizeof(Bits);
        for (int s = 0; s < K / slice; ++s) {
            for (int col = 0; col < N; ++col) {
                for (int t = 0; t < slice; ++t) {
                    const Bits raw = b_physical[(s * PhysicalCols + col) * slice + t];
                    reconstructed_b[(s * slice + t) * N + col] = decode_fixture<Format>(raw);
                }
            }
        }
        for (int row = 0; row < M; ++row) {
            for (int col = 0; col < N; ++col) {
                const int i = (tile * M + row) * N + col;
                const float* b_tile = dense_b.data() + tile * K * N;
                actual[i] = dense_at<K>(reconstructed.data(), reconstructed_b.data(), row, col);
                expected[i] = dense_at<K>(dense_a.data(), b_tile, row, col);
            }
        }
    }
#endif
    int mismatches = 0;
    for (int i = 0; i < Outputs; ++i) {
        if (actual[i] == expected[i]) continue;
        if (mismatches++ < 8) {
            std::fprintf(stderr, "%s tile=%d row=%d col=%d: sparse=%g dense=%g\n",
                         name, i / (M * N), (i / N) % M, i % N, actual[i], expected[i]);
        }
    }
    std::printf("%s %s: %d/%d exact, %d B tiles\n", name, mismatches ? "FAIL" : "PASS",
                Outputs - mismatches, Outputs, Tiles);
    return mismatches == 0;
}

}  // namespace

int main() {
#ifdef __CUDACC__
    int device;
    cudaDeviceProp props{};
    bf16_pack::check_cuda(cudaGetDevice(&device));
    bf16_pack::check_cuda(cudaGetDeviceProperties(&props, device));
    if (props.major != 9 || props.minor != 0) {
        std::fprintf(stderr, "This demo requires Hopper sm_90a; found %s (sm_%d%d)\n",
                     props.name, props.major, props.minor);
        return EXIT_FAILURE;
    }
    std::printf("GPU: %s | sparse WGMMA vs CUDA-core dense GEMM\n", props.name);
#else
    std::puts("CPU layout check only | reconstructed operands vs original dense operands");
#endif
    const bool bf16_ok = run_case<Bf16>("BF16 m64n8k32");
    const bool tf32_ok = run_case<Tf32>("TF32 m64n8k16");
    const bool fp8_ok = run_case<Fp8>("E4M3 m64n8k64");
    return bf16_ok && tf32_ok && fp8_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
