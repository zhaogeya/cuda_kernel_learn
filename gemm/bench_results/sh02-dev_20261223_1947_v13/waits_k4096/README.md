# GEMM v13 P6 等待分布与时间轴

2026-12-23，sh02-dev 177 号节点，B300，CUDA 13.0.88。使用 [v13 P6 快照](../v13_p6.cu)，M=N=K=4096，SMEM 6 级，TMEM 2 级。执行 10 次预热、5 批 CUDA Graph，每批 100 次。每个进程只保留最后一次调用的打点。轻量统计 5 个进程，逐事件时间轴 1 个进程，所有输出与 CUTLASS 逐元素一致。

- [交互式时间轴](k4096_cta0_run1.html) 和 [原始事件](k4096_cta0_run1.csv) 来自 CTA 0 单次调用。可选择稳态窗口、指定 Task 或筛选事件。使用相对周期绘制，原始 CSV 保留绝对 clock64 时间戳。已校验事件数、时间顺序、SMEM/TMEM 槽位和 phase。
- [汇总表](summary.csv) 由 waits_1.csv 至 waits_5.csv 计算。每轮 148 个 CTA，每个 CTA 的 6 个 Warp 分开统计。mean_cycles 是单个 CTA 对应 Warp 在该区间累计周期的均值。pct 是该区间周期总和除以对应 Warp 的计时总和。各 Warp 可并行等待。等待区间包含时钟读取、检查指令与调度开销，无法直接折算为可节省的时间。
- W0–3 的主要等待是 MMA 写好 TMEM，W4 等待释放 SMEM，W5 等待填好 SMEM。时钟读数与指令发射时间相关，同步引起的阻塞可能延后出现。W0–3 的 load_tmem 包括 TMEM 读取和等待完成。CTA 0 单独记录事件的版本会改变流水线节奏，统计请以轻量版为准。
- [采集日志](capture.log) 包含 GPU、寄存器、校验和性能。历史原版 89.888 µs，轻量版中位数 91.732 µs，时间轴版 109.587 µs。历史原版在同节点另一张卡测得。两个打点版本均无 spill。 [回收记录](cleanup.log)

本地重新生成图表可在本目录依次执行 `python3 summarize.py` 和 `python3 render.py`。已有 CUDA 副本及脚本可直接查看，工作区原始 kernel 未改动。
