// nvcc -std=c++17 -O2 -arch=sm_100a -DHGEMM_V1_DEMO kernel/hgemm_v1.cu -o /tmp/hgemm_v1
// PTX 指令与描述符位域见 NVIDIA PTX ISA 的 TensorCore 5th Generation Instructions。
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kBlockM = 128;       // 一个 CTA 计算的 D 行数，也是本 kernel 的线程数。
constexpr int kBlockN = 128;       // 一个 CTA 计算的 D 列数。
constexpr int kBlockK = 64;        // 一个 CTA 处理完整的 K 维，共 64 个元素。
constexpr int kMmaK = 16;          // SM100 上 dense .kind::f16 的单条 MMA 处理 K=16。
constexpr int kWarpSize = 32;      // 每个 warp 有 32 个线程。
constexpr int kTmemColumns = 512;  // 本 kernel 申请 SM100 的全部 512 列，D 实际用 128 列。

// tcgen05.mma 的 32 位 idesc。PTX 从 bit 0 开始编号：
// [5:4]   dtype=1，D 在 TMEM 中按 FP32 累加。
// [28:24] 写入 M/16=8，[22:17] 写入 N/8=16。硬件按对应单位解码为 128×128。
// 其余位为 0，在 .kind::f16 下表示 A/B 为 FP16、K-major、不取负且使用 dense MMA。
// 左移将各值放进指定位域，按位或合成 0x08200010。
constexpr std::uint32_t kInstructionDesc =
    (1u << 4) | ((kBlockM / 16u) << 24) | ((kBlockN / 8u) << 17);

// 返回 SMEM 数组中的 FP16 元素下标。每行 64 个 FP16，正好是一个 128B swizzle 跨度。
__device__ __forceinline__ int swizzled_offset(int row, int k) {
    constexpr int kElementsPerAtom = 16 / sizeof(__half);  // 16B 一组，每组 8 个 FP16。  k/8表示第几个atom
    // row * kBlockK 定位行首。将 k 拆成组号 k/8 和组内下标 k%8 后，
    // 异或只更新组号为 (k/8) ^ (row%8)，组内下标保持原值，因此每 8 行重复一次。
    // 例如 row=3、k=10 时，组号 1 变成 1^3=2，组内下标仍为 2，结果为 3*64+18=210。
    return row * kBlockK + (k ^ ((row & 7) * kElementsPerAtom));
}

// tcgen05.mma 的 A/B 操作数各使用一个 64 位 SMEM 描述符，编码起始位置和读入布局。
__device__ __forceinline__ std::uint64_t make_smem_desc(const __half* start) {
    // K-major 的 stride dimension byte offset 跨 8 行。每行 64×2B，故步长为 1024B。
    constexpr std::uint64_t kStrideBytes = 8 * kBlockK * sizeof(__half);
    constexpr std::uint64_t kSwizzle128B = 2ull << 61;  // [63:61]=2，128B swizzle，16B 一组。
    constexpr std::uint64_t kVersion = 1ull << 46;      // [48:46] 按 PTX 要求固定为 001。
    // K-major swizzle 布局下硬件不使用 LBO 计算步长，[30:16] 按文档填 1。
    constexpr std::uint64_t kLeadingOffset = 1ull << 16;
    // 将 C++ 通用指针转换为 shared 地址空间的字节地址，再按 PTX 格式编码。
    const auto addr = __cvta_generic_to_shared(start);
    // [45:32] 写入 1024B/16B=64。[14:0] 写入 (addr & 0x3ffff) >> 4，
    // 即保留字节地址的低 18 位，再以 16B 为单位编码。起始地址和步长均需 16B 对齐。
    // [51:49] 的 swizzle base offset 为 0，因为整个布局从 1024B 对齐的 SMEM 数组开始。
    return kSwizzle128B | kVersion | ((kStrideBytes >> 4) << 32) |
           kLeadingOffset | ((addr & 0x3ffffull) >> 4);
}

__device__ __forceinline__ bool elect_one() {
    std::uint32_t elected;
    // .reg .pred 声明谓词。elect.sync 用全 1 掩码从整个 warp 选出一个线程，
    // 只在选中的线程上将 leader 置真。下划线丢弃当选线程的 lane ID。
    // selp.u32 将 leader 转成 1 或 0，通过 %0 写入 elected，供 C++ 分支使用。
    asm volatile(
        "{ .reg .pred leader;\n\t"
        "elect.sync _|leader, 0xffffffff;\n\t"
        "selp.u32 %0, 1, 0, leader; }"
        : "=r"(elected));
    return elected != 0;
}

__device__ __forceinline__ void mma_f16(std::uint32_t tmem, std::uint64_t a_desc,
                                       std::uint64_t b_desc, bool accumulate) {
    // setp.ne.u32 比较 %4 与 0，生成 MMA 的 enable-input-d 谓词。
    // tcgen05.mma 由一个线程异步发出，.cta_group::1 使用本 CTA 的 TMEM，
    // .kind::f16 选择 16 位浮点输入类别，具体 A/B/D 类型由 %3 的 idesc 给出。
    // [%0] 是 D 的 TMEM 地址，%1/%2 是 A/B 的 SMEM 描述符。
    // 四个 %5 组成 128 位 TMEM lane 禁写掩码。全部为 0，允许写入所有 lane。
    // use_acc 为假时 D = A×B，为真时 D = A×B + D。这里 B 的逻辑形状为 K×N。
    // 内联 PTX 的 r/l 分别绑定 32/64 位寄存器。memory clobber 告知编译器有隐式访存。
    asm volatile(
        "{ .reg .pred use_acc;\n\t"
        "setp.ne.u32 use_acc, %4, 0;\n\t"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %5, %5, %5}, use_acc; }"
        :: "r"(tmem), "l"(a_desc), "l"(b_desc), "r"(kInstructionDesc),
           "r"(static_cast<std::uint32_t>(accumulate)), "r"(0u)
        : "memory");
}

__device__ __forceinline__ void load_tmem_row(std::uint32_t warp_tmem,
                                             std::uint32_t (&row)[kBlockN]) {
    // tcgen05.ld 将 TMEM 数据异步读到寄存器。warp 的 32 个线程共同执行，
    // .sync.aligned 要求全 warp 参与并执行同一条指令，且 [%128] 必须在 warp 内相同。
    // .32x32b 每个基本形状覆盖 32 条 TMEM lane、每条 lane 32 bit，也就是 1 列。
    // .x128 沿列重复该形状，整个 warp 读取 32×128 个值，每个线程取得一行 128 个值。
    // .b32 按位搬运。第一个冒号后的 128 个 =r 输出对应 %0–%127，
    // 第二个冒号后的 warp_tmem 是唯一输入，对应 %128。两组操作数均用于 ld。
    // wait::ld 无显式操作数，等待本线程此前发出的 tcgen05.ld 完成后才使用这些值。
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x128.b32 "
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
        : "memory");
}

// 一个 CTA 计算 D 的一个 128×128 tile，完整处理 K=64。
// __launch_bounds__ 告知编译器每个 CTA 最多用 128 个线程，实际线程数由 launch 指定。
__global__ __launch_bounds__(kBlockM) void hgemm_v1_kernel(
    const __half* a, const __half* b, __half* d, int n) {
    // tcgen05.alloc 将 32 位 TMEM 基址写到共享变量，随后其他 warp 也要读取它。
    __shared__ std::uint32_t tmem_base;
    // mbarrier 对象占 8B，PTX 要求其地址按 8B 对齐。
    __shared__ __align__(8) std::uint64_t mma_barrier;
    // A tile 为 [128,64]，B 在内存里为 [128,64]，各占 128×64×2B=16 KiB。
    // 128B swizzle 每 8 行重复一次，数组按 1024B 对齐让 swizzle base offset 为 0。
    __shared__ __align__(1024) __half a_smem[kBlockM * kBlockK];
    __shared__ __align__(1024) __half b_smem[kBlockN * kBlockK];

    const int tid = threadIdx.x;
    // 按 32 个线程一组得到 CTA 内的 warp 编号 0–3。
    const int warp = tid / kWarpSize;
    // grid.x 沿 M 分块，grid.y 沿 N 分块。乘 tile 的对应大小得到全局行、列起点。
    const std::size_t m_start = static_cast<std::size_t>(blockIdx.x) * kBlockM;
    const std::size_t n_start = static_cast<std::size_t>(blockIdx.y) * kBlockN;
    // 内联 PTX 的 [%0] 需要 shared 地址空间中的 32 位字节地址。
    const auto barrier_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(&mma_barrier));

    // mbarrier.init.shared::cta.b64 由线程 0 将本 CTA 的 barrier 初始化为 phase 0，
    // 每个 phase 期待 1 次 arrive。下面一个 commit 跟踪 4 条 MMA，合起来只发 1 次 arrive。
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(barrier_addr) : "memory");
    }
    // tcgen05.alloc.cta_group::1 由一个完整 warp 执行，warp 0 的 32 个线程传相同参数。
    // 本用法要求列数为 [32,512] 内的 2 的幂，申请的每列包含全部 TMEM lane。
    // .shared::cta.b32 指定硬件将 32 位 TMEM 基址写入 [%0] 指向的 tmem_base。
    if (warp == 0) {
        const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(&tmem_base));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                     :: "r"(addr), "r"(kTmemColumns) : "memory");
    }
    // fence.proxy.async.shared::cta 对 shared 访问在 generic 与 async proxy 之间建立顺序。
    // fence.mbarrier_init.release.cluster 为此前的 mbarrier.init 建立 cluster 作用域的 release 顺序。
    // CTA 同步后，各线程都可使用已初始化的 barrier 和 warp 0 写出的 TMEM 基址。
    asm volatile("fence.proxy.async.shared::cta;\n\t"
                 "fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();
    const std::uint32_t tmem = tmem_base;

    // tid 对 A 是 tile 内的 M 行号，对按 [N,K] 存放的 B 是 tile 内的 N 行号。
    // 两个全局行号都乘以行宽 64 得到元素偏移。每个线程搬运 A 和 B 的各一整行。
    const __half* a_row = a + (m_start + tid) * kBlockK;
    const __half* b_row = b + (n_start + tid) * kBlockK;
    for (int k = 0; k < kBlockK; ++k) {        //128个线程，每个线程负责一行
        // 按逻辑 K 递增读取全局内存，再将同一个 (tid,k) 映射到 swizzle 后的共享内存位置。
        const int dst = swizzled_offset(tid, k);
        a_smem[dst] = a_row[k];
        b_smem[dst] = b_row[k];
    }
    // A/B 的普通 shared 写属于 generic proxy，MMA 的 shared 读属于 async proxy。
    // 写入线程先执行 proxy fence，再由 CTA 同步汇合，之后才让发指令的线程启动 MMA。
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();

    // warp 0 全员参加 elect.sync，只有选中的线程发 MMA 和 commit。
    if (warp == 0 && elect_one()) {
        // 沿 K 取 4 段，起点为 0、16、32、48。FP16 指针加 k 对应字节增量 0、32、64、96，
        // 因而每段描述符的起始地址都满足 16B 对齐。每次读取 A 的 128×16 和 B 的逻辑 16×128。
        // k != 0 控制是否读取同一 TMEM 地址上的旧 D。第一段直接写入，后面三段相加。
        #pragma unroll
        for (int k = 0; k < kBlockK; k += kMmaK) {
            mma_f16(tmem, make_smem_desc(a_smem + k), make_smem_desc(b_smem + k), k != 0);
        }
        // tcgen05.commit 让 mbarrier 跟踪同一线程此前发出的 4 条异步 MMA。
        // .arrive::one 在它们都完成后将 barrier 的未到达计数减 1。
        // .shared::cluster 表示指令使用 cluster shared 地址窗口，这里指向本 CTA 的 barrier。
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(barrier_addr) : "memory");
    }

    // 所有线程用 mbarrier.try_wait.parity 等待 phase 0 完成。0 是期望完成的 phase 奇偶位。
    // @!ready bra 只在 ready 为假时跳回标签重试。
    // tcgen05.fence::after_thread_sync 将后续异步 tcgen05.ld 排在这次线程间同步之后。
    asm volatile(
        "{ .reg .pred ready;\n\t"
        "wait_mma:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], 0;\n\t"
        "@!ready bra wait_mma;\n\t"
        "tcgen05.fence::after_thread_sync; }"
        :: "r"(barrier_addr) : "memory");

    // TMEM 地址高 16 位是 TMEM lane，低 16 位是列。warp*32 得到 lane 起点
    // 0、32、64、96，左移 16 位只改 lane 字段，列起点沿用 tmem 的低 16 位。
    // warp 内线程的 lane ID 选择该组中的一行，因此线程 tid 最终取得 tile 的第 tid 行。
    std::uint32_t row[kBlockN];
    const std::uint32_t warp_tmem = tmem + (static_cast<std::uint32_t>(warp * kWarpSize) << 16);
    load_tmem_row(warp_tmem, row);
    // D 是行主序，[m_start+tid,n_start] 的元素偏移为全局行号乘整矩阵列数 n，再加列起点。
    __half* d_row = d + (m_start + tid) * n + n_start;
    #pragma unroll
    for (int col = 0; col < kBlockN; ++col) {
        // __uint_as_float 重新解释 FP32 位模式，__float2half_rn 再按最近偶数舍入为 FP16。
        d_row[col] = __float2half_rn(__uint_as_float(row[col]));
    }

    // 等所有 warp 完成 TMEM 读取后再释放，由 warp 0 全员执行两条 .sync.aligned 指令。
    // relinquish_alloc_permit 声明本 CTA 不再申请 TMEM。dealloc 用原基址和原列数归还分配。
    __syncthreads();
    if (warp == 0) {
        asm volatile(
            "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n\t"
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
            :: "r"(tmem), "r"(kTmemColumns) : "memory");
    }
}

}  // namespace

// A[M,K]、B[N,K]、D[M,N] 均为连续的行主序设备张量，D = A * B^T。
cudaError_t launch_hgemm_v1(const __half* a, const __half* b, __half* d,
                            int m, int n, int k, cudaStream_t stream = nullptr) {
    // kernel 按完整 tile 访存，所以要求 M、N 为正且能整除对应 tile，K 固定为 64。
    if (m <= 0 || n <= 0 || m % kBlockM != 0 || n % kBlockN != 0 || k != kBlockK) {
        return cudaErrorInvalidValue;
    }
    // 分别计算 M、N 方向的 tile 数。每个 CTA 启动 128 线程，动态共享内存为 0B。
    const dim3 grid(m / kBlockM, n / kBlockN);
    hgemm_v1_kernel<<<grid, kBlockM, 0, stream>>>(a, b, d, n);
    // 读取 CUDA 的最近错误状态。kernel 在 stream 中异步执行。
    return cudaGetLastError();
}

#ifdef HGEMM_V1_DEMO
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

bool check_gemm(int m, int n) {
    // 主机缓冲区分别容纳 A[M,64]、B[N,64] 和 D[M,N] 的 FP16 元素。
    std::vector<__half> a(m * kBlockK);
    std::vector<__half> b(n * kBlockK);
    std::vector<__half> d(m * n);
    // 固定随机种子便于复现。整数 [-4,4] 除以 8 得到 [-0.5,0.5] 内可精确表示的 FP16 值。
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> values(-4, 4);
    for (auto& value : a) value = __float2half_rn(values(rng) / 8.0f);
    for (auto& value : b) value = __float2half_rn(values(rng) / 8.0f);

    __half* device;
    // 一次分配三段连续显存。size() 是元素数，乘 sizeof(__half) 才是字节数。
    check_cuda(cudaMalloc(&device, (a.size() + b.size() + d.size()) * sizeof(__half)));
    __half* a_dev = device;
    // __half* 加元素数，分别跨过 A 段和 B 段，定位每个矩阵的起始地址。
    __half* b_dev = a_dev + a.size();
    __half* d_dev = b_dev + b.size();
    // 先拷入两个输入，在默认 stream 启动 kernel，再同步拷回输出用于主机校验。
    check_cuda(cudaMemcpy(a_dev, a.data(), a.size() * sizeof(__half), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(b_dev, b.data(), b.size() * sizeof(__half), cudaMemcpyHostToDevice));
    check_cuda(launch_hgemm_v1(a_dev, b_dev, d_dev, m, n, kBlockK));
    check_cuda(cudaMemcpy(d.data(), d_dev, d.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    check_cuda(cudaFree(device));

    // CPU 逐项验证 D[row,col]，即 A 第 row 行和按 [N,K] 存放的 B 第 col 行的点积。
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            float expected = 0.0f;
            for (int k = 0; k < kBlockK; ++k) {
                // A 和 B 每行都有 64 个元素，用行号 * 64 + k 取对应的 FP16 值。
                expected += __half2float(a[row * kBlockK + k]) * __half2float(b[col * kBlockK + k]);
            }
            // D 用 N 作行跨度。每项乘积是 1/64 的整数倍，64 项和的绝对值最多为 16，
            // 这个范围内的所有 1/64 整数倍都能用 FP16 精确表示，因此可以直接比较。
            const float actual = __half2float(d[row * n + col]);
            if (actual != expected) {
                std::fprintf(stderr, "D[%d,%d]: got %g, expected %g\n", row, col, actual, expected);
                return false;
            }
        }
    }
    std::printf("PASS: M=%d N=%d K=%d\n", m, n, kBlockK);
    return true;
}

}  // namespace

int main() {
    // 先验证单个 tile，再验证 2×3 个 tile 的网格，两个用例都通过才返回成功退出码。
    return check_gemm(128, 128) && check_gemm(256, 384) ? EXIT_SUCCESS : EXIT_FAILURE;
}
#endif
