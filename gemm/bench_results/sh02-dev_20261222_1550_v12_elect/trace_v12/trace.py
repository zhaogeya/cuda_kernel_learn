#!/usr/bin/env python3
"""Generate a v12 tracing copy. Only the explicit 'capture' action invokes CUDA."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
from collections import Counter

HERE = Path(__file__).resolve().parent
GEMM = HERE.parent
# The annotation sites below are line numbers in this exact kernel snapshot.
V12 = "23b9ce9e2bb4784147a38b210aea4b13f8ed607e7885564f8ad511a5938b8cad"
BENCH = "c9449dcd0fe517e5b44e89e1f8f02e58b1158177498460674ab6e3e89ffff557"
M = N = 4096
CTAS = 148


def source(name, digest):
    data = (GEMM / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{name} 已变化，请先核对埋点位置和基准入口。")
    return data.decode()


def kernel(text):
    """Only add probes to a generated copy. Read adjacent boundaries before logging."""
    lines = text.splitlines()
    before, after = {}, {}
    after[212] = (
        "        using VKind = v12trace::Kind;\n"
        "        v12trace::Recorder trace{bidx == v12trace::cta && (warp < 4 ? lane == 0 : elect_one_sync()), int(warp), 0};"
    )

    def region(start, end, label, args=""):
        indent = lines[start - 1][:len(lines[start - 1]) - len(lines[start - 1].lstrip())]
        params = ", " + args if args else ""
        before[start] = f"{indent}const auto t_{label} = trace.tick();"
        after[end] = (f"{indent}trace.emit(VKind::{label}, t_{label}, "
                      f"trace.tick(){params});")

    region(231, 242, "init")
    region(244, 244, "init_sync")
    region(248, 250, "prefetch", "bidx, 0, 0")
    region(253, 253, "alloc")
    region(255, 255, "ready_sync")

    # Two TMA loads share one transaction barrier. The first pair is in prefetch.
    before[268] = "                    const auto t0 = trace.tick();"
    after[268] = "                    const auto t1 = trace.tick();"
    after[273] = """                    const auto t2 = trace.tick();
                    trace.emit(VKind::wait_empty, t0, t1, task, loop, pipe, -1, empty_phase);
                    trace.emit(VKind::issue_tma, t1, t2, task, loop, pipe);"""

    region(286, 286, "wait_tmem_empty", "task, -1, -1, tmem_pipe, tmem_empty_phase")
    before[290] = "                    const auto t0 = trace.tick();"
    after[290] = """                    const auto t1 = trace.tick();
                    v12trace::Tick t2 = 0, t3 = 0;"""
    before[305] = "                        t2 = trace.tick();"
    after[305] = "                        t3 = trace.tick();"
    after[307] = """                    trace.emit(VKind::wait_full, t0, t1, task, loop, pipe, tmem_pipe, full_phase);
                    trace.emit(VKind::issue_mma, t1, t2, task, loop, pipe, tmem_pipe);
                    trace.emit(VKind::commit_empty, t2, t3, task, loop, pipe, tmem_pipe);"""
    region(311, 312, "commit_tmem_full", "task, -1, -1, tmem_pipe")

    # Keep trace stores out of the critical TMEM read -> release interval.
    before[327] = "                const auto t0 = trace.tick();"
    after[327] = "                const auto t1 = trace.tick();"
    after[332] = "                const auto t2 = trace.tick();"
    after[342] = """                const auto t3 = trace.tick();
                trace.emit(VKind::wait_tmem_full, t0, t1, task, -1, -1, tmem_pipe, tmem_full_phase);
                trace.emit(VKind::load_tmem, t1, t2, task, -1, -1, tmem_pipe);
                trace.emit(VKind::release_tmem, t2, t3, task, -1, -1, tmem_pipe);"""
    before[344] = "                const auto t4 = trace.tick();"
    after[364] = "                const auto t5 = trace.tick();"
    after[369] = """                const auto t6 = trace.tick();
                trace.emit(VKind::convert_smem, t4, t5, task, -1, -1, tmem_pipe);
                trace.emit(VKind::smem_sync, t5, t6, task, -1, -1, tmem_pipe);"""
    before[371] = "                    const auto t7 = trace.tick();"
    # Separate the adjacent PTX statements without changing their order.
    after[374] = """                        ::: "memory"
                    );
                    const auto t8 = trace.tick();
                    asm volatile("""
    after[377] = """                    const auto t9 = trace.tick();
                    trace.emit(VKind::issue_store, t7, t8, task, -1, -1, tmem_pipe);
                    trace.emit(VKind::wait_group_read, t8, t9, task, -1, -1, tmem_pipe);"""
    region(379, 382, "store_sync", "task, -1, -1, tmem_pipe")
    region(388, 388, "final_sync")
    # Only Warp 0 allocates/deallocates. Do not include false-branch intervals.
    before[389] = "        if (warp == 0) {\n            const auto t_dealloc = trace.tick();"
    lines[388] = ""  # replace the original single-statement if with the braced one
    after[390] = """            trace.emit(VKind::dealloc, t_dealloc, trace.tick());
        }
        trace.finish();"""

    result = []
    for i, line in enumerate(lines, 1):
        if i in before:
            result.append(before[i])
        result.append(line)
        if i in after:
            result.append(after[i])
    return "\n".join(result).replace("launch_gemm_v10", "launch_candidate").replace(
        "gemm_v10", "gemm_v12_trace")


def driver(text):
    # Reuse the original fill, layout, CUTLASS oracle and full matrix validation.
    # No graph capture or benchmark timing here. A launch overwrites the trace.
    a = text.index("template<class Launch>")
    b = text.index("}  // namespace", a)
    text = text[:a] + text[b:]
    a = text.index("    if (argc != 7)")
    b = text.index("    cudaDeviceProp prop", a)
    text = text[:a] + """    if (argc != 4) return 1;
    const int m = 4096, n = 4096, k = std::atoi(argv[1]);
    if (k < 64 || k > V12_TRACE_MAX_K || k % 64) return 1;
""" + text[b:]
    a = text.index("    double cutlass_us =")
    b = text.index("    std::vector<__half> actual", a)
    text = text[:a] + """    CHECK(gemm.run(stream));
    for (int i = 0; i < 10; ++i)
        CHECK(launch_candidate(a, b, d, m, n, k, stream));
    CHECK(cudaMemsetAsync(d, 0xff, mn * sizeof(__half), stream));
    CHECK(cudaStreamSynchronize(stream));
    CHECK(launch_candidate(a, b, d, m, n, k, stream));
    CHECK(cudaStreamSynchronize(stream));

""" + text[b:]
    a = text.index('    std::printf("RESULT')
    return text[:a] + r'''    std::printf("K=%d mismatches=%zu\n", k, mismatches);
    if (mismatches) return 2;
    v12trace::dump(argv[3], std::atoi(argv[2]), m, n, k);
    return 0;
}
'''


def prepare(args):
    body = kernel(source("gemm_v12.cu", V12))
    bench = driver(source("bench_gemm.cu", BENCH))
    tasks = len(range(args.cta, (M//128)*(N//128), CTAS))
    # W5: three events per K tile, two per output task. W0: eight per task.
    capacity = 6 + tasks * max(8, 3 * (max(args.k)//64) + 2)
    defines = (f"#define V12_TRACE_CTA {args.cta}\n"
               f"#define V12_TRACE_MAX_K {max(args.k)}\n"
               f"#define V12_TRACE_CAPACITY {capacity}\n")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "events.cuh").write_bytes((HERE / "events.cuh").read_bytes())
    (out / "trace.cu").write_text(defines + '#include "events.cuh"\n' + body + "\n" + bench)
    (out / "config.json").write_text(json.dumps(dict(
        kernel_sha256=V12, benchmark_sha256=BENCH, m=M, n=N, k=args.k,
        cta=args.cta, runs=args.runs, capacity_per_warp=capacity), indent=2))
    return out


def read_events(path):
    """Check one CSV at its boundary. Never mix clocks from different launches."""
    with path.open(newline="") as f:
        rows = [{key: (val if key == "event" else int(val))
                 for key, val in row.items()} for row in csv.DictReader(f)]
    launch = {(r["m"], r["n"], r["k"], r["cta"], r["sm"], r["run"]) for r in rows}
    if len(launch) != 1:
        raise ValueError(f"{path}: expected one launch, CTA and SM")
    m, n, k, cta, _, _ = launch.pop()
    tasks = len(range(cta, m//128 * (n//128), CTAS))
    tiles = tasks * (k//64)
    expected = [6 + 8*tasks] + [3 + 6*tasks]*3 + [3 + 2*tiles-1, 3 + 3*tiles + 2*tasks]
    counts = Counter(r["warp"] for r in rows)
    if counts != Counter(dict(enumerate(expected))):
        raise ValueError(f"{path}: incomplete warp streams {counts}, expected {expected}")
    last = [0]*6
    seq = [0]*6
    origin = min(r["start_cycle"] for r in rows)
    for r in rows:
        w, a, b = r["warp"], r["start_cycle"], r["end_cycle"]
        if r["seq"] != seq[w] or a < last[w] or b < a or r["cycles"] != b-a:
            raise ValueError(f"{path}: invalid clock interval W{w} #{r['seq']}")
        seq[w] += 1
        last[w] = b
        # Subtract using Python integers before passing to JS. The raw CSV keeps uint64.
        r["start_cycle"], r["end_cycle"] = a-origin, b-origin
    return str(origin), rows


def render(path):
    origin, rows = read_events(path)
    template = (HERE / "timeline.html.in").read_text()
    html = template.replace("__ORIGIN__", origin).replace(
        "__EVENTS__", json.dumps(rows, separators=(",", ":")).replace("<", "\\u003c"))
    dest = path.with_suffix(".html")
    dest.write_text(html)
    print(f"{dest}   {len(rows)} events")


def capture(args, out):
    cutlass = args.cutlass.expanduser().resolve()
    cmd = [args.nvcc, "-O3", "-std=c++17", "-lineinfo", "--expt-relaxed-constexpr",
           "-gencode=arch=compute_103a,code=sm_103a", "-Xptxas=-v",
           "-I" + str(cutlass / "include"), "-I" + str(cutlass / "tools/util/include"),
           "trace.cu", "-lcuda", "-o", "trace_v12"]
    with (out / "capture.log").open("w") as log:
        def execute(command, timeout):
            print(shlex.join(command), file=log, flush=True)
            subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT,
                           timeout=timeout, check=True)
        execute(cmd, 600)
        for k in args.k:
            for run in range(1, args.runs+1):
                name = f"k{k}_cta{args.cta}_run{run}.csv"
                execute(["./trace_v12", str(k), str(run), name], 120)
                render(out / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "capture"):
        p = sub.add_parser(action)
        p.add_argument("--out", type=Path, required=True, help="new output directory")
        p.add_argument("--cta", type=int, default=0)
        p.add_argument("--k", type=int, nargs="+", default=[64, 4096])
        p.add_argument("--runs", type=int, default=1)
        if action == "capture":
            p.add_argument("--cutlass", type=Path, default=Path(os.getenv("CUTLASS_DIR", "~/cutlass")))
            p.add_argument("--nvcc", default=os.getenv("NVCC", "nvcc"))
    p = sub.add_parser("render")
    p.add_argument("csv", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "render":
        for path in args.csv:
            render(path)
        return
    if not 0 <= args.cta < CTAS or args.runs < 1:
        parser.error("CTA must be 0..147 and runs must be positive")
    if len(set(args.k)) != len(args.k) or any(k < 64 or k % 64 for k in args.k):
        parser.error("K values must be distinct positive multiples of 64")
    out = prepare(args)
    print(out / "trace.cu", flush=True)
    if args.action == "capture":
        capture(args, out)


if __name__ == "__main__":
    main()
