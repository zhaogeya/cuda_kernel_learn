# GEMM v11 逐事件采集

从仓库的 kernel 目录使用。脚本只在本机读写，不执行 SSH、集群调度或清理。原始 gemm_v11.cu 和 bench_gemm.cu 保持不变。脚本按当前文件哈希定位埋点，若之后修改了源码，应同时检查 trace.py 的行号和插入点。

## 只生成源码

```bash
python3 gemm/trace_v11/trace.py prepare --out gemm/bench_results/v11_trace_src
```

此步骤只写入 trace.cu、events.cuh 和 config.json，不编译、不访问 GPU。prepare 和 capture 各自创建新目录，互相独立。未指定子命令时仅显示用法。

## 将来在 B300 环境采集

以下命令会启动 GPU 工作，仅在需要采集时使用。默认 M=N=4096，K 为 64 和 4096，采第 0 个 CTA，运行 1 轮。可用 --cta 指定 0 到 147，--k 指定若干个正的 64 倍数，--runs 指定独立进程轮数。使用 CUDA 13 的 nvcc、sm_103a 和与基准一致的 CUTLASS 4.8.0。

```bash
python3 gemm/trace_v11/trace.py capture --cutlass ~/cutlass \
    --out gemm/bench_results/v11_trace --cta 0 --k 64 4096 --runs 1
```

每个 K、每轮独立启动。沿用基准的矩阵布局与输入种子。先用 CUTLASS 生成参考，预热埋点版 10 次，再重置输出并单独执行一次。每个 Warp 的写入游标从零开始，最后一次调用覆盖预热记录。输出矩阵与参考逐元素相等且有限后才写 CSV。编译与校验日志在 capture.log。

## 查看与离线重绘

每次调用输出一份 CSV 和配套的单文件 HTML，例如 k4096_cta0_run1.csv 和 k4096_cta0_run1.html。打开 HTML 可滚轮缩放、拖动平移、按输出块定位、按 Warp 和事件筛选表格。点击表格行会放大事件附近的六条轨道。在没有 CUDA 的电脑上，也可以仅用 Python 标准库从 CSV 重新生成同名 HTML。

```bash
python3 gemm/trace_v11/trace.py render gemm/bench_results/v11_trace/k4096_cta0_run1.csv
```

- CSV 的 start_cycle 和 end_cycle 是原始 64 位时钟值，cycles 为两者之差。HTML 先用整数减去六条轨道的最早起点，再交给浏览器。只对齐同次调用、同一 CTA 中的六个 Warp。不要把不同轮次的时间戳拼接。
- seq 是 Warp 内的事件顺序。task 是输出块全局编号，按 148 递增。k_tile 从 0 开始，覆盖 64 个 K 元素。smem_stage、tmem_stage 和 phase 分别是实际槽位和等待所用的 parity。不适用的字段为 -1。
- W4 的 prefetch 包含首对 A/B 请求。之后每个 K 分块分别记录 wait_empty 和 issue_tma。
- W5 每个输出块记录 wait_tmem_empty 和 commit_tmem_full。每个 K 分块记录 wait_full、issue_mma 和 commit_empty。issue_mma 包含 fence、描述符准备和 4 条 MMA，commit_empty 是单独的提交区间。
- W0–3 分别记录 wait_tmem_full、load_tmem、release_tmem、convert_smem、smem_sync 和 store_sync。release_tmem 包含四个 Warp 的同步，仅 W0 的 lane 0 发出 arrive。W0 另有两次 TMA store 加 commit 的 issue_store，以及独立的 wait_group_read。
- 设输出块数为 Q，K 分块总数为 L=Q×K/64。算上启动和结束，W0 应有 6+8Q 个事件，W1–3 各有 3+6Q 个，W4 有 2+2L 个，W5 有 3+3L+2Q 个。离线渲染前核对事件数、Warp 内序号和时间顺序。

## 解释边界

每个 Warp 只由 lane 0 写入独立缓冲区。区间反映埋点版执行时的 Warp 读钟边界，异步 TMA 和 MMA 的实际完成时刻不能由发射区间直接得到。wait_group.read 0 对应源 SMEM 可复用。BAR.SYNC.DEFER_BLOCKING 可能将实际等待延后，不能将紧邻 barrier 的短区间当作完整同步开销。时间轴留白包含未埋点的指令和记录开销，不能直接认定为流水线气泡。读钟和写记录会影响调度，性能比较仍使用无埋点的原版。
