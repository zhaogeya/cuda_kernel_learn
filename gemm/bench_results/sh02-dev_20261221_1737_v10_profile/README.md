# B300 上的 GEMM v10 与 CUTLASS

2026-12-21 · sh02-dev · host-10-119-80-32 · NVIDIA B300 SXM6 AC，GPU 0 · SM 10.3

**优化顺序取决于 K。** K=4096 时，优先缩短 MMA 发射路径。K=64 时，优先改 Epilogue 的共享内存写回，再检查 TMA store 等待读取完成的开销。两组实验都没有显示 HBM 吞吐饱和。

## 无采集器的性能基线

M=N=4096，A、B 和输出为 FP16，FP32 累加。v10 采用 4 级 SMEM、2 级 TMEM，双方 tile 均为 128×128×64。

| K | v10 µs | CUTLASS µs | v10 TFLOP/s | CUTLASS TFLOP/s | v10 达到 CUTLASS | 耗时差 µs |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 131.254 | 89.484 | 1047.1 | 1535.9 | 68.18% | 41.770 |
| 64 | 16.171 | 9.092 | 132.8 | 236.2 | 56.23% | 7.078 |

数据来自 [基准逐轮结果](bench_runs.csv) 和 [性能汇总](bench_summary.csv)。使用相同的 fill 函数与种子 12345、0xacf12783，先 CUTLASS 再 v10。各预热 10 次，CUDA Graph 每次执行 100 个 GEMM，CUDA Event 计时，5 轮取中位数，再对 3 个独立进程的结果分别取中位数。主机端 tensor map 编码不在计时窗内。TFLOP/s 用 2MNK 计算，性能占比为 CUTLASS 耗时除以 v10 耗时。6 次基准、8 次 NCU、10 次埋点进程均逐元素检查最终输出，24 次 mismatches 全为 0。

## K=4096 · 主循环

- Tensor 管线活跃周期占比为 44.98% 对 65.83%，相差 20.85 个百分点。v10 执行 1289 万条 Warp 指令，CUTLASS 执行 706 万条。两者 L2 命中率约 92%，v10 的 DRAM 吞吐占峰值 6.50%。清缓存后两者 Tensor 活跃占比依然为 45.34% 对 65.20%。
- v10 的 TMA Warp 有 65.99% 的角色时间在等 SMEM 空位，Epilogue Warp 0 有 88.37% 在等 TMEM 结果。MMA Warp 等可复用 TMEM 仅占 0.33%，等输入就绪占 17.40%，发射区间占 70.31%。这些观察共同指向主循环的消费和发射节奏。单独增加输入缓冲级数的优先级较低。
- [原版 SASS](baseline_sass.txt) 中，v10 一组四条 `UTCHMMA` 的相邻静态指令位置差为 21、21、21。中间可见地址计算、`ELECT`、`R2UR.BROADCAST` 和分支。CUTLASS 对应组为 4、4、1，直接使用 uniform 寄存器做增量计算。静态距离不等于周期数。建议先单独测试预计算各 stage 的 descriptor 基值，按 16 字节单位更新 K 子块偏移，检查广播和选举指令能否减少。复测要看原版耗时和 Tensor 活跃占比，当前数据不能将整个差距归到一条指令上。

## K=64 · 固定开销与 Epilogue

每个输出 tile 只做一次 K 循环。148 个持久 CTA 分配 1024 个输出 tile，136 个 CTA 各处理 7 个，12 个各处理 6 个。

- Warp 0 每 CTA 的启动区间约 790 cycles，其中 TMEM 分配约 255 cycles，二者有包含关系。每个输出 tile 的转换和写 SMEM 区间约 2052 cycles，两个 TMA store、commit 和 wait_group.read 合计约 1111 cycles，两段合占 Warp 0 角色区间的 78.61%。这些工作会随输出 tile 重复。K=64 的总时间仍包含一次 MMA、输入搬运和调度，不能直接当作纯固定开销。
- MMA 等 TMEM 空位占 65.51%，Epilogue Warp 0 等 TMEM 满只占 4.82%。当前 tile 在写回前已经释放 TMEM，但 Epilogue 完成写回阶段后才进入下一轮读取。消费者落后时，两级 TMEM 也会被占满。
- v10 的共享内存 store 指令计数为 475,432，CUTLASS 为 65,832。store bank conflicts 为 1,417,347 对 21,657，清缓存时为 1,417,230 对 44,971。v10 的 [写回循环](src/gemm_v10.cu#L316) 中，每个 lane 处理一行，同一 i 时行跨度为 128 字节，swizzle 只取行号低 3 位。一个 Warp 中相隔 8 行的 4 个 lane 对 16 位标量写会落到同一 bank 的不同字。反汇编中 v10 可见大量 `STS.U16`，CUTLASS 使用 `STS.128`。计数覆盖全 kernel，冲突数比值不直接等于可得加速比。
- 建议先实验连续 8 个 half 打包为一次对齐的 128 位写，保持 128B swizzle 与两个 128×64 TMA 盒子的布局。核对结果、SASS 和冲突计数后，再单独评估输出 SMEM 双缓冲以重叠 store 与下一块处理。当前 `wait_group.read 0` 允许复用源 SMEM，埋点无法单独分出全局写入完成时间。

## NCU 原始报告

每行的链接可用 Nsight Compute 打开。先看同一 K、相同 cache-control 的一对。下表耗时来自 NCU 单次采集，仅用于核对报告，短 kernel 对采集环境尤其敏感。

| K | cache | 报告 | NCU µs | Tensor 活跃 % | DRAM 吞吐 % | L2 命中 % | SMEM store 冲突 |
|---:|---|---|---:|---:|---:|---:|---:|
| 4096 | none | [v10](reports/v10_k4096_none.ncu-rep) | 132.672 | 44.98 | 6.50 | 92.08 | 1,465,298 |
| 4096 | none | [cutlass](reports/cutlass_k4096_none.ncu-rep) | 93.184 | 65.83 | 9.39 | 91.89 | 341,248 |
| 4096 | all | [v10](reports/v10_k4096_all.ncu-rep) | 132.704 | 45.34 | 8.34 | 87.93 | 1,464,425 |
| 4096 | all | [cutlass](reports/cutlass_k4096_all.ncu-rep) | 91.776 | 65.20 | 12.31 | 88.10 | 319,326 |
| 64 | none | [v10](reports/v10_k64_none.ncu-rep) | 19.488 | 4.69 | 0.09 | 98.05 | 1,417,347 |
| 64 | none | [cutlass](reports/cutlass_k64_none.ncu-rep) | 12.608 | 7.41 | 0.25 | 96.35 | 21,657 |
| 64 | all | [v10](reports/v10_k64_all.ncu-rep) | 19.872 | 4.52 | 0.71 | 27.60 | 1,417,230 |
| 64 | all | [cutlass](reports/cutlass_k64_all.ncu-rep) | 12.736 | 6.78 | 1.12 | 60.86 | 44,971 |

`none` 不主动清缓存，`all` 在回放前清 GPU 缓存。使用 [NCU CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) 的 `--set full --launch-skip 5 --launch-count 1 --clock-control none --import-source yes`，按函数名分别匹配 gemm_v10、device_kernel，各 40 passes。每个配置只采一份，未锁频，回放间的缓存与频率会有波动。NCU 提示 6 个 ctc 收发计数器不可用，表中指标均成功取得。Tensor 活跃列取 `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`，它与按有效 FLOP 计算的吞吐占比含义不同。

[NCU 指标汇总](ncu_summary.csv) 保留原始指标名，[metrics](metrics/) 含每份报告的 raw CSV、details 文本和 none 配置的 CUDA 源码视图。CUTLASS 通过内存文件编译，源码视图里的部分路径显示为 /proc 下的文件描述符。两份本地 SASS 可离线查阅。v10 为 148 CTA × 192 线程，139 寄存器/线程，162 KiB SMEM/CTA，CUTLASS 为 1024 CTA × 256 线程，77 寄存器/线程，210 KiB SMEM/CTA。调度与资源配置有差异。

## clock64 分角色计时

仅给 [v10 独立副本](src/v10_clock.cu) 埋点。每个 K 运行 5 个独立进程，每次保留最后一次 kernel 的 148 CTA × 6 Warp，每 Warp 由 lane 0 回写一条累计记录。共 8,880 条，按进程、K、CTA、Warp 检查了唯一性。[原始记录](clock_warps.csv) · [按 Warp 汇总和分位数](clock_summary.csv) · [实际计时指令](clock_sass.txt)

| Warp | 区间 | 计数单位 | K=4096 周期 / 占比 | K=64 周期 / 占比 |
|---|---|---|---:|---:|
| 4 TMA | wait_empty | 预取后每个 K tile | 349.9 / 65.99% | 80.7 / 10.94% |
| 4 TMA | issue_tma | 预取后每个 K tile | 120.2 / 22.66% | 157.4 / 21.32% |
| 5 MMA | wait_tmem_empty | 输出 tile | 112.6 / 0.33% | 1680.6 / 65.51% |
| 5 MMA | wait_full | K tile | 92.8 / 17.40% | 107.7 / 4.20% |
| 5 MMA | issue_mma | K tile | 375.0 / 70.31% | 400.6 / 15.62% |
| 0 Epilogue | wait_tmem_full | 输出 tile | 30636.1 / 88.37% | 194.1 / 4.82% |
| 0 Epilogue | load_tmem | 输出 tile | 229.0 / 0.66% | 223.6 / 5.56% |
| 0 Epilogue | convert_smem | 输出 tile | 2129.2 / 6.14% | 2052.4 / 51.01% |
| 0 Epilogue | store_group | 输出 tile | 1210.1 / 3.49% | 1110.6 / 27.60% |

- 周期取区间累计周期除以事件总数。占比取区间累计周期除以同一 Warp 的 role 累计周期。role 从初始化、首次预取和 TMEM 分配后的同步结束开始，到最终 CTA 同步前为止。不同 Warp 并行，各角色占比不能相加，也不能解释成整核加速空间。P50、P90 统计每个 CTA 样本的平均每事件周期。
- wait 包含检查开销，即使已就绪也有耗时。issue_mma 包括 fence、描述符计算、四条 MMA、empty commit 和 Warp 同步，Tensor Core 可异步执行。convert_smem 包含转换、写入、fence 和同步指令。仅 Warp 0 的 lane 0 发起 store_group，其余三个 Epilogue Warp 的明细见 CSV。
- SASS 在 store_sync 与 tail 使用 `BAR.SYNC.DEFER_BLOCKING`，紧随的读钟无法覆盖完整等待。原始数字保留，汇总标记 deferred_barrier_exclude，这两项不用于归因。其他紧邻 barrier 的区间也按代码段解释。循环控制、未覆盖指令和计时开销会留下余量。
- 埋点使寄存器从 139 变为 160，两个版本均为零 stack frame、零 spill。埋点中位耗时 134.156 µs 和 16.665 µs，相对基准分别增加 2.21% 和 3.06%。计时用于定位阶段，性能比较使用第一张表。

## 复核与归档

- [环境](environment.txt) · [集群节点](sh02-node.txt) · [NCU 日志](ncu_run.log) · [埋点日志](clock_run.log) · [清理记录](cleanup.log)。CUDA 13.0.88，driver 580.95.05，NCU 2025.3.1，CUTLASS 4.8.0，提交 `0b55a2f691d69981583568fd9eb69687b1f0de8a`。编译选项和筛选条件见 [src](src/)。
- 在本目录运行 `shasum -a 256 -c reports.sha256` 核对下载报告，`python3 src/analyze.py` 可离线重建 CSV。采集时使用 remote_base.py 拼接 collect_ncu.py 或 collect_clock.py，并从标准输入传入源码及 CUTLASS 头文件的压缩 tar 流。脚本为本次采集快照，路径和 GPU UUID 对应本次节点。
- 已逐文件移除节点端报告、上传的源码、可执行文件与私有 NCU 锁文件。临时目录已移除并核对不存在，GPU 0 最终为 0 MiB、无计算进程。

