# GEMM v9 独立的 TMA、MMA 和 Epilogue 循环

2026-12-21，在 yc-dev 的 host-10-119-80-32 上使用同一张 NVIDIA B300 SXM6 AC（GPU-fbebd55a-e1d0-2958-14ba-7dea431d0072）。CUDA 13.0.88，sm_103a，驱动 580.95.05，CUTLASS 4.8.0。基线采用已消除栈帧的 v8。

## 同卡对照

M=N=4096，耗时单位为 µs。每个 K 交替顺序跑 6 对，奇数轮先 v8，偶数轮先 v9。表中用两版各自的中位数计算 1 − v9 / v8。最后一列按 2MNK 计算。

| K | v8 | v9 | 耗时降幅 | v9 更快的轮数 | v9 TFLOP/s |
|---|---:|---:|---:|---:|---:|
| 64 | 19.224 | 17.691 | +7.98% | 6/6 | 121.39 |
| 192 | 23.625 | 21.438 | +9.26% | 6/6 | 300.52 |
| 256 | 25.658 | 23.376 | +8.89% | 6/6 | 367.46 |
| 4096 | 233.886 | 225.186 | +3.72% | 6/6 | 610.34 |

## v9 的执行顺序

- 保留 v8 的首块预取、148 个 CTA、每 CTA 192 线程、128×128×64 分块、两个 SMEM stage 和单个 128 列 TMEM 累加区。
- [Warp 4 lane 0](../../gemm_v9.cu#L235) 从 stage 1 开始，只跳过本 CTA 首个已预取的 K tile。后续 task 从 K=0 开始，SMEM stage 与 phase 跨 task 延续。
- [Warp 5](../../gemm_v9.cu#L252) 每个 task 等一次 TMEM 空闲，再按 K tile 等 SMEM 就绪。lane 0 发起 MMA，逐块提交 empty，最后提交 TMEM full。
- [Warp 0–3](../../gemm_v9.cu#L280) 只按 task 循环。四个 warp 读完 TMEM 后释放累加区，再转换和写回结果。
- 输入路径的 fence.proxy.async 从公共 K 循环移到 mbarrier 初始化后、首次 CTA 同步前。输出路径继续在写完 SMEM 后执行 fence。测量覆盖这些改动的合计效果，无法单独量化每项的贡献。
- ptxas 显示每线程寄存器由 148 降至 137。两版均为 0 B 栈帧、0 B spill，SASS 中均无 LDL 和 STL。

## 校验和复现

沿用 bench_gemm.cu，FP16 输入，A[M,K] 和 B[N,K] 行主序，计算 A × Bᵀ，种子 12345 和 0xacf12783，FP32 累加、FP16 输出。每个进程分别预热 10 次，CUDA Graph 捕获 100 次 GEMM，以 CUDA Event 计时 5 次回放，取折算到单次 GEMM 的中位数。计时不含主机端 Tensor Map 编码。

每个进程完成计时后检查最后一次的整张输出矩阵。56 次正式运行均与 CUTLASS 逐元素相等，v9 共 32 次，覆盖 12 个尺寸。8 个补充尺寸覆盖空闲 CTA、恰好 148 个任务、149 个任务和奇偶 K tile 等情况。试跑和补充尺寸均不计入性能表。

[源文件差异](v9.diff) · [文件校验](sha256.txt) · [编译与试跑](build.log) · [命令](commands.txt) · [逐次数据](results.csv) · [对比与极值](compare.csv) · [运行日志](runs.log) · [临时 Pod 回收](cleanup.log)
