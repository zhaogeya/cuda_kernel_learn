# GEMM v12 单版本实测

2026-12-22 · yc-dev · host-10-119-80-33 · B300 SXM6 AC · driver 580.95.05 · CUDA 13.0.88 · sm_103a

[原版源码](gemm_v12.cu) 的 SHA-256 为 `54459d1f9365c3f6bda3daf3106b72d889d4aa8a298a5096cecce7385a81cfdf`。SMEM 4 级，TMEM 2 级，148 CTA × 192 线程。内核符号沿用 gemm_v10，构建时将 launch_gemm_v10 映射到 launch_candidate。本次只计时 v12。

## 原版计时

M=N=4096，输入和输出 FP16，FP32 累加。沿用种子 12345 和 0xacf12783。每进程先用 CUTLASS 4.8.0 生成一次未计时的参考输出。v12 预热 10 次，每个 CUDA Graph 执行 100 次 GEMM，CUDA Event 测 5 轮，单轮除以 100 后取中位数，再汇总 6 个独立进程。24 次最终矩阵与参考逐元素相等，全部有限。

| K | 中位数 µs | 最小–最大 µs | TFLOP/s |
|---:|---:|---:|---:|
|64|9.753|9.744–9.758|220.19|
|192|10.692|10.687–10.699|602.52|
|256|11.417|11.402–11.426|752.40|
|4096|123.131|123.087–123.142|1116.21|

[逐次数据](results.csv) · [汇总](summary.csv) · [日志](runs.log) · [编译命令](build.sh) · [计时脚本](run.sh) · [SASS](v12.sass#L558)

原版每线程 140 个寄存器，stack frame 和 spill 均为 0。第一组 UTCHMMA 静态指令地址为 0x1100、0x11f0、0x12e0、0x13d0，位置差均为 15 个指令槽。前两条之间还存在 ELECT 与 5 条 R2UR.BROADCAST。指令槽间距不能作为执行周期。

## 实测流水线

| K | CTA | SM | 事件数 | 交互时间轴 | 原始周期 |
|---:|---:|---:|---:|---|---|
|64|0|142|251|[HTML](k64_cta0_run1.html)|[CSV](k64_cta0_run1.csv)|
|4096|0|142|2456|[HTML](k4096_cta0_run1.html)|[CSV](k4096_cta0_run1.csv)|

[生成脚本](trace_v12/trace.py) 按本次快照定位埋点。[埋点源码](trace/trace.cu) 在每个 K 预热 10 次后重置输出，独立执行一次，校验两份输出全矩阵零差异。每次只跟踪 CTA 0 内六个 warp 的 lane 0，覆盖任务 0、148、296、444、592、740、888。检查了事件数、序号、时间顺序、SMEM 和 TMEM 槽位与 phase。HTML 可离线缩放、拖动和筛选。

K=4096 时 W5 的 448 个 issue_mma 区间中位数为 245 cycles，含 fence、描述符准备和四次发射。K=64 时 W0 的七个 wait_group_read 区间中位数为 1063 cycles。异步发射不代表硬件完成，wait_group.read 只等到源 SMEM 可以复用。埋点版使用 161 个寄存器，读钟和记录会扰动调度。时间轴空白含未埋点代码与记录开销。

## NCU 与环境

[Pod 环境](env.txt) 中的 ncu 启动器找不到 Nsight Compute 安装目录。驱动 RmProfilingAdminOnly=1，非特权 Pod 无对应权限。[已有 SSH 路径](host-check.log) 查不到分配给该 Pod 的 GPU UUID，未在 SSH 目标运行测试。没有生成 ncu-rep。[下载校验](transfer.log) · [临时 Pod 回收](cleanup.log)
