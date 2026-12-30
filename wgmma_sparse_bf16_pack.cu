#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

namespace bf16_pack {

// One BF16 A tile for wgmma.mma_async.sp.m64nNk32, sp-sel = 0.
// BF16 values are stored as raw bits so packing preserves their representation.
using Bf16Bits = std::uint16_t;
using Word = std::uint32_t;
constexpr int M = 64;
constexpr int K = 32;
constexpr int Threads = 128;

struct PackedTile {
    Bf16Bits a[M][K / 2];
    Word a_regs[Threads][4];
    Word sp_meta[Threads];
    bool invalid[Threads];
};

HOST_DEVICE bool is_zero(Bf16Bits value) {
    return (value & 0x7fffu) == 0;
}

// Select exactly two slots. If the group contains fewer than two nonzeros,
// keep the earliest available zero slots too, then store in position order.
HOST_DEVICE bool pack_group(const Bf16Bits* in, Bf16Bits* out, Word& code) {
    int nonzeros = 0;
    for (int p = 0; p < 4; ++p) {
        nonzeros += !is_zero(in[p]);
    }
    if (nonzeros > 2) {
        out[0] = out[1] = 0;
        code = 0x4;
        return false;
    }

    int zeros_to_keep = 2 - nonzeros;
    int slot = 0;
    code = 0;
    for (int p = 0; p < 4; ++p) {
        if (is_zero(in[p])) {
            if (zeros_to_keep == 0) continue;
            --zeros_to_keep;
        }
        out[slot] = in[p];
        code |= Word(p) << (2 * slot);
        ++slot;
    }
    return true;
}

// Each thread owns four groups in the register-source A layout.
// Nibbles in lane_codes follow the order of the four A registers.
HOST_DEVICE Word pack_a_lane(const Bf16Bits* input, PackedTile& out, int tid) {
    const int row = 16 * (tid / 32) + (tid % 32) / 4;
    const int group = tid % 4;
    Word lane_codes = 0;
    out.invalid[tid] = false;
    for (int reg = 0; reg < 4; ++reg) {
        const int r = row + 8 * (reg % 2);
        const int g = group + 4 * (reg / 2);
        Bf16Bits* pair = &out.a[r][2 * g];
        Word code;
        if (!pack_group(input + r * K + 4 * g, pair, code)) {
            out.invalid[tid] = true;
        }
        out.a_regs[tid][reg] = Word(pair[0]) | (Word(pair[1]) << 16);
        lane_codes |= code << (4 * reg);
    }
    return lane_codes;
}

HOST_DEVICE Word gather_sp_meta(const Word* lane_codes, int tid) {
    const int lane_in_group = tid % 4;
    if (lane_in_group >= 2) return 0;  // Ignored by WGMMA for sp-sel = 0.

    const int first_tid = tid - lane_in_group;
    const int shift = 8 * lane_in_group;  // Select original K=[0,16) or [16,32).
    Word meta = 0;
    for (int j = 0; j < 4; ++j) {
        const Word row_pair = (lane_codes[first_tid + j] >> shift) & 0xffu;
        meta |= (row_pair & 0xfu) << (4 * j);
        meta |= (row_pair >> 4) << (16 + 4 * j);
    }
    return meta;
}

#ifdef __CUDACC__
__global__ void pack_tile(const Bf16Bits* input, PackedTile* output) {
    __shared__ Word lane_codes[Threads];
    const int tid = threadIdx.x;
    lane_codes[tid] = pack_a_lane(input, *output, tid);
    __syncthreads();
    output->sp_meta[tid] = gather_sp_meta(lane_codes, tid);
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#endif

void require(bool condition, const char* message, int index) {
    if (!condition) {
        std::fprintf(stderr, "%s at index %d\n", message, index);
        std::exit(EXIT_FAILURE);
    }
}

int demo() {
    constexpr int positions[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
    constexpr Word codes[6] = {0x4, 0x8, 0xc, 0x9, 0xd, 0xe};
    std::array<Bf16Bits, M * K> input{};
    for (int row = 0; row < M; ++row) {
        for (int g = 0; g < K / 4; ++g) {
            const int pattern = (row + g) % 6;
            const int base = row * K + 4 * g;
            // Two finite BF16 values with distinct signs and varying bit patterns.
            input[base + positions[pattern][0]] = Bf16Bits(0x3f80 + row);
            input[base + positions[pattern][1]] = Bf16Bits(0xbf80 + row + g);
        }
    }

    PackedTile out{};
#ifdef __CUDACC__
    Bf16Bits* device_input;
    PackedTile* device_output;
    constexpr std::size_t input_bytes = M * K * sizeof(Bf16Bits);
    check_cuda(cudaMalloc(&device_input, input_bytes));
    check_cuda(cudaMalloc(&device_output, sizeof(out)));
    check_cuda(cudaMemcpy(device_input, input.data(), input_bytes, cudaMemcpyHostToDevice));
    pack_tile<<<1, Threads>>>(device_input, device_output);
    check_cuda(cudaGetLastError());
    check_cuda(cudaMemcpy(&out, device_output, sizeof(out), cudaMemcpyDeviceToHost));
    check_cuda(cudaFree(device_output));
    check_cuda(cudaFree(device_input));
#else
    // Optional CPU check of the same packing and gather functions.
    Word lane_codes[Threads];
    for (int tid = 0; tid < Threads; ++tid) {
        lane_codes[tid] = pack_a_lane(input.data(), out, tid);
    }
    for (int tid = 0; tid < Threads; ++tid) {
        out.sp_meta[tid] = gather_sp_meta(lane_codes, tid);
    }
#endif

    for (int tid = 0; tid < Threads; ++tid) {
        require(!out.invalid[tid], "More than two nonzeros in an A group, thread", tid);
        if (tid % 4 >= 2) require(out.sp_meta[tid] == 0, "Unused sp-meta, thread", tid);
    }
    for (int row = 0; row < M; ++row) {
        for (int g = 0; g < K / 4; ++g) {
            const int pattern = (row + g) % 6;
            const Bf16Bits* dense = input.data() + row * K + 4 * g;
            const Bf16Bits* pair = &out.a[row][2 * g];
            const int group_base = 32 * (row / 16) + 4 * (row % 8);
            const int meta_tid = group_base + g / 4;
            const int bit = 16 * ((row / 8) % 2) + 4 * (g % 4);
            const int a_tid = group_base + g % 4;
            const int a_reg = 2 * (g / 4) + (row / 8) % 2;
            require(((out.sp_meta[meta_tid] >> bit) & 0xfu) == codes[pattern],
                    "Wrong sp-meta nibble, thread", meta_tid);
            require(pair[0] == dense[positions[pattern][0]] &&
                    pair[1] == dense[positions[pattern][1]], "Wrong packed A, row", row);
            require(out.a_regs[a_tid][a_reg] == (Word(pair[0]) | (Word(pair[1]) << 16)),
                    "Wrong A register, thread", a_tid);
        }
    }

    std::printf("A_packed[0] (raw BF16):");
    for (Bf16Bits value : out.a[0]) std::printf(" %04x", unsigned(value));
    std::printf("\n");
    for (int tid = 0; tid < Threads; ++tid) {
        std::printf("warp %d lane %2d  sp-meta=%08x%s  A regs =", tid / 32, tid % 32,
                    unsigned(out.sp_meta[tid]), tid % 4 < 2 ? "         " : " (unused)");
        for (Word value : out.a_regs[tid]) std::printf(" %08x", unsigned(value));
        std::printf("\n");
    }
    std::puts("PASS: packed A, all A registers and all sp-meta fields");
    return EXIT_SUCCESS;
}

}  // namespace bf16_pack

#undef HOST_DEVICE
#ifndef WGMMA_PACK_LIBRARY
int main() { return bf16_pack::demo(); }
#endif
