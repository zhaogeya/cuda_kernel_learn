#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

namespace tf32_fp8_pack {

// Single-tile A packing for Hopper wgmma.mma_async.sp, sp-sel = 0.
// Input elements are already encoded as TF32 or FP8.
using Word = std::uint32_t;
using Byte = std::uint8_t;
constexpr int M = 64;
constexpr int Threads = 128;

struct Tf32 {
    using Bits = Word;
    static constexpr int K = 16;
    static constexpr int Width = 2;
    static constexpr int GroupsPerReg = 1;

    HOST_DEVICE static Byte pack_group(const Bits* in, Bits* out) {
        const bool nz0 = (in[0] & 0x7fffffffu) != 0;
        const bool nz1 = (in[1] & 0x7fffffffu) != 0;
        if (nz0 && nz1) return 0;  // Invalid 1:2 group.
        out[0] = in[nz1];
        return nz1 ? 0xe : 0x4;
    }
};

struct Fp8 {
    using Bits = Byte;
    static constexpr int K = 64;
    static constexpr int Width = 4;
    static constexpr int GroupsPerReg = 2;

    HOST_DEVICE static Byte pack_group(const Bits* in, Bits* out) {
        int nonzeros = 0;
        for (int p = 0; p < 4; ++p) nonzeros += (in[p] & 0x7fu) != 0;
        if (nonzeros > 2) return 0;  // Invalid 2:4 group.

        int zeros_to_keep = 2 - nonzeros;
        int slot = 0;
        Byte code = 0;
        for (int p = 0; p < 4; ++p) {
            if ((in[p] & 0x7fu) == 0) {
                if (zeros_to_keep == 0) continue;
                --zeros_to_keep;
            }
            out[slot] = in[p];
            code |= Byte(p << (2 * slot));
            ++slot;
        }
        return code;
    }
};

template<class Format>
using Nibbles = Byte[M][Format::K / Format::Width];

template<class Format>
struct PackedTile {
    typename Format::Bits a[M][Format::K / 2];
    Word a_regs[Threads][4];
    Word sp_meta[Threads];
    bool invalid[Threads];
};

template<class Format>
HOST_DEVICE void pack_a_lane(const typename Format::Bits* input, PackedTile<Format>& out,
                             Nibbles<Format>& codes, int tid) {
    constexpr int keep = Format::Width / 2;
    constexpr int groups_per_reg = Format::GroupsPerReg;
    constexpr int bits_per_value = 8 * sizeof(typename Format::Bits);
    const int row = 16 * (tid / 32) + (tid % 32) / 4;
    const int group_in_warp = tid % 4;
    bool invalid = false;
    for (int reg = 0; reg < 4; ++reg) {
        const int r = row + 8 * (reg % 2);
        const int first_g = groups_per_reg * (group_in_warp + 4 * (reg / 2));
        Word a_reg = 0;
        for (int j = 0; j < groups_per_reg; ++j) {
            const int g = first_g + j;
            auto* packed = &out.a[r][g * keep];
            Byte code = Format::pack_group(input + r * Format::K + g * Format::Width, packed);
            if (code == 0) {
                invalid = true;
                for (int v = 0; v < keep; ++v) packed[v] = 0;
                code = 0x4;
            }
            codes[r][g] = code;
            for (int v = 0; v < keep; ++v) {
                a_reg |= Word(packed[v]) << (bits_per_value * (j * keep + v));
            }
        }
        out.a_regs[tid][reg] = a_reg;
    }
    out.invalid[tid] = invalid;
}

template<class Format>
HOST_DEVICE Word gather_sp_meta(const Nibbles<Format>& codes, int tid) {
    const int row = 16 * (tid / 32) + (tid % 32) / 4;
    const int lane = tid % 4;
    Word meta = 0;
    if constexpr (Format::K == Tf32::K) {
        if (lane >= 2) return 0;  // Ignored by WGMMA for sp-sel = 0.
        for (int j = 0; j < 4; ++j) {
            const int g = 4 * lane + j;
            meta |= Word(codes[row][g]) << (4 * j);
            meta |= Word(codes[row + 8][g]) << (16 + 4 * j);
        }
    } else {
        const int r = row + 8 * (lane % 2);
        const int first_g = 8 * (lane / 2);
        for (int j = 0; j < 8; ++j) {
            meta |= Word(codes[r][first_g + j]) << (4 * j);
        }
    }
    return meta;
}

#ifdef __CUDACC__
template<class Format>
__global__ void pack_tile(const typename Format::Bits* input, PackedTile<Format>* out) {
    __shared__ Nibbles<Format> codes;
    const int tid = threadIdx.x;
    pack_a_lane<Format>(input, *out, codes, tid);
    __syncthreads();
    out->sp_meta[tid] = gather_sp_meta<Format>(codes, tid);
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#endif

template<class Format>
void run_pack(const typename Format::Bits* input, PackedTile<Format>& out) {
#ifdef __CUDACC__
    using Bits = typename Format::Bits;
    constexpr std::size_t input_bytes = M * Format::K * sizeof(Bits);
    Bits* device_input;
    PackedTile<Format>* device_output;
    check_cuda(cudaMalloc(&device_input, input_bytes));
    check_cuda(cudaMalloc(&device_output, sizeof(out)));
    check_cuda(cudaMemcpy(device_input, input, input_bytes, cudaMemcpyHostToDevice));
    pack_tile<Format><<<1, Threads>>>(device_input, device_output);
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(&out, device_output, sizeof(out), cudaMemcpyDeviceToHost));
    check_cuda(cudaFree(device_output));
    check_cuda(cudaFree(device_input));
#else
    Nibbles<Format> codes;
    for (int tid = 0; tid < Threads; ++tid) pack_a_lane<Format>(input, out, codes, tid);
    for (int tid = 0; tid < Threads; ++tid) out.sp_meta[tid] = gather_sp_meta<Format>(codes, tid);
#endif
}

void require(bool ok, const char* message, int index) {
    if (!ok) {
        std::fprintf(stderr, "%s at index %d\n", message, index);
        std::exit(EXIT_FAILURE);
    }
}

template<class Format>
void demo(const char* name) {
    using Bits = typename Format::Bits;
    constexpr bool tf32 = Format::K == Tf32::K;
    constexpr int keep = Format::Width / 2;
    constexpr int groups = Format::K / Format::Width;
    constexpr int groups_per_reg = Format::GroupsPerReg;
    constexpr int bits_per_value = 8 * sizeof(Bits);
    constexpr unsigned masks[] = {0x3, 0x5, 0x9, 0x6, 0xa, 0xc};
    constexpr Byte fp8_codes[] = {0x4, 0x8, 0xc, 0x9, 0xd, 0xe};

    std::array<Bits, M * Format::K> input{};
    Bits expected_a[M][Format::K / 2]{};
    Word expected_meta[Threads]{};
    Word expected_regs[Threads][4]{};

    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < groups; ++g) {
            const int pattern = (r + r / 8 + g + g / 4) % (tf32 ? 2 : 6);
            const unsigned mask = tf32 ? 1u << pattern : masks[pattern];
            const Byte code = tf32 ? (pattern == 0 ? 0x4 : 0xe) : fp8_codes[pattern];
            const int lane_base = 32 * (r / 16) + 4 * (r % 8);
            const int row_half = (r % 16) / 8;
            const int meta_lane = tf32 ? g / 4 : row_half + 2 * (g / 8);
            const int meta_bit = tf32 ? 16 * row_half + 4 * (g % 4) : 4 * (g % 8);
            expected_meta[lane_base + meta_lane] |= Word(code) << meta_bit;

            const int a_tid = lane_base + (g / groups_per_reg) % 4;
            const int a_reg = row_half + 2 * (g / (4 * groups_per_reg));
            int slot = 0;
            for (int p = 0; p < Format::Width; ++p) {
                if (((mask >> p) & 1u) == 0) continue;
                const Word value = tf32 ? 0x3f800000u + (Word(r * groups + g) << 13)
                                        : (slot == 0 ? 0x28u : 0xa8u) + (2 * r + g) % 32;
                input[r * Format::K + Format::Width * g + p] = Bits(value);
                expected_a[r][keep * g + slot] = Bits(value);
                const int a_bit = bits_per_value * (keep * (g % groups_per_reg) + slot);
                expected_regs[a_tid][a_reg] |= value << a_bit;
                ++slot;
            }
        }
    }

    PackedTile<Format> out{};
    run_pack<Format>(input.data(), out);
    for (int tid = 0; tid < Threads; ++tid) {
        require(!out.invalid[tid], "Too many nonzeros, thread", tid);
        require(out.sp_meta[tid] == expected_meta[tid], "Wrong sp-meta, thread", tid);
        for (int reg = 0; reg < 4; ++reg) {
            require(out.a_regs[tid][reg] == expected_regs[tid][reg], "Wrong A register, thread", tid);
        }
    }
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < Format::K / 2; ++c) {
            require(out.a[r][c] == expected_a[r][c], "Wrong packed A, row", r);
        }
    }

    std::printf("\n%s  A_packed[0] =", name);
    for (Bits value : out.a[0]) std::printf(" %0*x", int(2 * sizeof(Bits)), unsigned(value));
    std::printf("\n");
    for (int tid = 0; tid < Threads; ++tid) {
        const char* usage = tf32 && tid % 4 >= 2 ? " (unused)" : "";
        std::printf("warp %d lane %2d  sp-meta=%08x%s  A regs =", tid / 32, tid % 32,
                    unsigned(out.sp_meta[tid]), usage);
        for (Word value : out.a_regs[tid]) std::printf(" %08x", unsigned(value));
        std::printf("\n");
    }
    std::puts("PASS: packed A, all A registers and all sp-meta words");
}

}  // namespace tf32_fp8_pack

#undef HOST_DEVICE
#ifndef WGMMA_PACK_LIBRARY
int main() {
    using namespace tf32_fp8_pack;
    demo<Tf32>("TF32 m64nNk16");
    demo<Fp8>("FP8 E4M3 m64nNk64");
    return EXIT_SUCCESS;
}
#endif
