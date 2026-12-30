void dump_stats(const char*);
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

template<class Launch>
double time_us(cudaStream_t stream, int warmup, int iters, int rounds, Launch launch) {
    for (int i = 0; i < warmup; ++i) launch();
    CHECK(cudaStreamSynchronize(stream));

    // Capture a whole batch so host-side launch gaps, including TMA descriptor
    // encoding, are outside the events for both implementations.
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < iters; ++i) launch();
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK(cudaGraphUpload(exec, stream));
    CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));
    std::vector<double> samples;
    for (int r = 0; r < rounds; ++r) {
        CHECK(cudaEventRecord(begin, stream));
        CHECK(cudaGraphLaunch(exec, stream));
        CHECK(cudaEventRecord(end, stream));
        CHECK(cudaEventSynchronize(end));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, begin, end));
        samples.push_back(ms * 1000.0 / iters);
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    std::sort(samples.begin(), samples.end());
    return (samples[(rounds - 1) / 2] + samples[rounds / 2]) / 2;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr, "Use bench_gemm.py to specify M N K warmup iters rounds\n");
        return 1;
    }
    const int m = std::atoi(argv[1]), n = std::atoi(argv[2]), k = std::atoi(argv[3]);
    const int warmup = std::atoi(argv[4]), iters = std::atoi(argv[5]), rounds = std::atoi(argv[6]);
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
    // One untimed reference for the full matrix correctness check.
    CHECK(gemm.run(stream));
    CHECK(cudaStreamSynchronize(stream));
    double candidate_us = time_us(stream, warmup, iters, rounds, [&] {
        CHECK(launch_candidate(a, b, d, m, n, k, stream));
    });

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
    std::printf("RESULT %.9f %zu\n", candidate_us, mismatches);
    if (!mismatches) dump_stats(argv[7]);
    return mismatches ? 2 : 0;
}
