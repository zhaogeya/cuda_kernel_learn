#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace v13trace {
using Tick = unsigned long long;

// One invocation, one selected CTA, one private stream per warp.
// B300 v13: 128x128 output tile, 64-wide K tile, six warps per CTA.
struct alignas(16) Event {
    Tick start, end;
    int task, tile;
    int16_t kind, smem, tmem, phase;
};
static_assert(sizeof(Event) == 32);

#define V13_EVENTS(X) \
    X(init) X(init_sync) X(prefetch) X(alloc) X(ready_sync) \
    X(wait_empty) X(issue_tma) X(wait_tmem_empty) X(wait_full) \
    X(issue_mma) X(commit_empty) X(commit_tmem_full) \
    X(wait_tmem_full) X(load_tmem) X(release_tmem) X(convert_smem) \
    X(smem_sync) X(issue_store) X(wait_group_read) X(store_sync) \
    X(final_sync) X(dealloc)
#define V13_ID(x) x,
enum class Kind : int16_t { V13_EVENTS(V13_ID) };
#undef V13_ID
#define V13_LABEL(x) #x,
constexpr const char* labels[] = { V13_EVENTS(V13_LABEL) };
#undef V13_LABEL
#undef V13_EVENTS

// The generator sizes this for the largest requested K. W5 has three
// events per K tile plus two per task. W0 has eight per task.
constexpr int capacity = V13_TRACE_CAPACITY;
constexpr int cta = V13_TRACE_CTA;
struct Stream {
    int count, sm;
    Event events[capacity];
};
__device__ Stream streams[6];

struct Recorder {
    bool selected;
    int warp;
    int cursor;

    __device__ __forceinline__ Tick tick() const {
        // Keep clock reads uniform within the CTA where the kernel is converged.
        // Only emit() and finish() select the recording thread for the global writes.
        if (blockIdx.x != cta) return 0;
        asm volatile("" ::: "memory");
        Tick t = clock64();
        asm volatile("" :: "l"(t) : "memory");
        return t;
    }

    __device__ __forceinline__ void emit(Kind kind, Tick start, Tick end,
            int task = -1, int tile = -1, int smem = -1, int tmem = -1, int phase = -1) {
        if (!selected) return;
        streams[warp].events[cursor++] = {
            start, end, task, tile, static_cast<int16_t>(kind), static_cast<int16_t>(smem),
            static_cast<int16_t>(tmem), static_cast<int16_t>(phase)
        };
    }

    __device__ __forceinline__ void finish() const {
        if (!selected) return;
        unsigned sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        streams[warp].sm = static_cast<int>(sm);
        streams[warp].count = cursor;
    }
};

// Called only after the last launch and full output validation. Every launch
// starts cursor at zero, so no timestamp is inherited from a warmup launch.
inline void dump(const char* path, int run, int m, int n, int k) {
    std::vector<Stream> host(6);
    auto status = cudaMemcpyFromSymbol(host.data(), streams, 6 * sizeof(Stream));
    if (status != cudaSuccess) {
        std::fprintf(stderr, "trace copy failed: %s\n", cudaGetErrorString(status));
        std::exit(3);
    }
    FILE* f = std::fopen(path, "w");
    if (!f) { std::perror(path); std::exit(3); }
    std::fprintf(f, "run,m,n,k,cta,sm,warp,seq,task,k_tile,smem_stage,tmem_stage,phase,event,start_cycle,end_cycle,cycles\n");
    for (int w = 0; w < 6; ++w) {
        const Stream& s = host[w];
        for (int i = 0; i < s.count; ++i) {
            const auto& e = s.events[i];
            std::fprintf(f, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%s,%llu,%llu,%llu\n",
                         run,m,n,k,cta,s.sm,w,i,e.task,e.tile,e.smem,e.tmem,e.phase,
                         labels[e.kind],e.start,e.end,e.end-e.start);
        }
    }
    if (std::fclose(f)) { std::perror(path); std::exit(3); }
}
} // namespace v13trace
