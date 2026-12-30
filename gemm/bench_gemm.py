#!/usr/bin/env python3
"""Build six standalone SM100 GEMM benchmarks and compare each against CUTLASS.

  python3 bench_gemm.py --cutlass ~/cutlass
  python3 bench_gemm.py --shape 4096 4096 64 --shape 4096 4096 4096

Requires CUDA 12.8+ and a Blackwell-capable CUTLASS checkout. Select the GPU
with CUDA_VISIBLE_DEVICES. Each timing is the median of per-round means in us.
"""
import argparse
import csv
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from datetime import datetime


HERE = Path(__file__).resolve().parent
FIELDS = ("version", "M", "N", "K", "status", "gemm_us", "cutlass_us",
          "gemm_tflops", "cutlass_tflops", "speedup_vs_cutlass", "mismatches",
          "warmup", "iters", "rounds", "arch", "log")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cutlass", type=Path,
                        default=Path(os.getenv("CUTLASS_DIR", "~/cutlass")),
                        help="CUTLASS source root (default: $CUTLASS_DIR or ~/cutlass)")
    parser.add_argument("--nvcc", default=os.getenv("NVCC", "nvcc"))
    parser.add_argument("--arch", default="sm_103a", choices=["sm_100a", "sm_103a"],
                        help="sm_103a for B300 (default), sm_100a for B200")
    parser.add_argument("--shape", nargs=3, type=int, action="append", metavar=("M", "N", "K"),
                        help="repeatable; default: 4096 4096 64 and 4096 4096 4096")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=100, help="GEMMs per CUDA graph")
    parser.add_argument("--rounds", type=int, default=5, help="timed graph replays")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per run, excluding build")
    parser.add_argument("--out-dir", type=Path, help="directory for binaries, logs and results.csv")
    args = parser.parse_args()
    args.shape = args.shape or [(4096, 4096, 64), (4096, 4096, 4096)]
    for m, n, k in args.shape:
        if min(m, n, k) <= 0 or m % 128 or n % 128 or k % 64:
            parser.error("M and N must be positive multiples of 128, K a positive multiple of 64")
    if min(args.warmup, args.iters, args.rounds, args.timeout) < 1:
        parser.error("warmup, iters, rounds and timeout must be positive")
    args.cutlass = args.cutlass.expanduser().resolve()
    if not shutil.which(args.nvcc):
        parser.error(f"{args.nvcc} not found. Set NVCC or add the CUDA toolkit bin directory to PATH.")
    for header in ("include/cutlass/cutlass.h", "tools/util/include/cutlass/util/packed_stride.hpp"):
        if not (args.cutlass / header).is_file():
            parser.error(f"Missing {args.cutlass / header}. Set --cutlass to the CUTLASS source root.")
    return args


def execute(command, log, timeout=None):
    command = list(map(str, command))
    with log.open("w", encoding="utf-8") as f:
        print("$", shlex.join(command), file=f, flush=True)
        try:
            result = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"Timed out after {timeout}s", file=f)
            return "TIMEOUT"
    return "OK" if result.returncode == 0 else f"EXIT_{result.returncode}"


def build(args, out):
    # -arch=sm_103a also emits generic compute_103 PTX, which rejects tcgen05.
    virtual_arch = args.arch.replace("sm_", "compute_")
    flags = [args.nvcc, "-O3", "-std=c++17", f"-gencode=arch={virtual_arch},code={args.arch}",
             "--expt-relaxed-constexpr", "-Xptxas=-v"]
    common = out / "bench_gemm.o"
    print(f"Building CUTLASS SM100 reference from {args.cutlass}", flush=True)
    log = out / "build_cutlass.log"
    status = execute(flags + [f"-I{args.cutlass}/include", f"-I{args.cutlass}/tools/util/include",
                              "-c", HERE / "bench_gemm.cu", "-o", common], log)
    if status != "OK":
        sys.exit(f"CUTLASS build failed. See {log}\n{log.read_text(errors='replace')[-1800:]}")
    binaries = {}
    for version in range(1, 7):
        name = f"gemm_v{version}"
        log = out / f"build_{name}.log"
        print(f"Building {name} ...", end=" ", flush=True)
        # Only the launcher symbol is renamed. Each binary has its own CUDA context
        # at runtime, so a fault in one kernel does not poison the next benchmark.
        status = execute(flags + [f"-Dlaunch_{name}=launch_candidate", HERE / f"{name}.cu",
                                  common, "-lcuda", "-o", out / name], log)
        if status == "OK":
            binaries[version] = out / name
            print("OK")
        else:
            print(f"FAILED (see {log})")
    return binaries


def measure(args, out, binaries, version, shape):
    m, n, k = shape
    name = f"gemm_v{version}"
    row = dict(version=name, M=m, N=n, K=k, arch=args.arch, warmup=args.warmup,
               iters=args.iters, rounds=args.rounds)
    if version not in binaries:
        return dict(row, status="BUILD_FAILED", log=f"build_{name}.log")
    if version <= 2 and k != 64:
        return dict(row, status="SKIP_K64_ONLY")
    log = out / f"{name}_{m}x{n}x{k}.log"
    status = execute([binaries[version], m, n, k, args.warmup, args.iters, args.rounds],
                     log, args.timeout)
    row.update(log=log.name, status=status)
    lines = log.read_text(errors="replace").splitlines()
    result = next((s for s in lines if s.startswith("RESULT ")), None)
    if not result:
        return dict(row, status="NO_RESULT" if status == "OK" else status)
    _, ours, baseline, wrong = result.split()
    row["mismatches"] = int(wrong)
    if row["mismatches"]:
        return dict(row, status="MISMATCH")
    if status != "OK":
        return row
    us, ref_us = float(ours), float(baseline)
    if min(us, ref_us) <= 0:
        return dict(row, status="INVALID_TIMING")
    work = 2 * m * n * k / 1e6  # divide by microseconds to get TFLOP/s
    row.update(gemm_us=f"{us:.4f}", cutlass_us=f"{ref_us:.4f}",
               gemm_tflops=f"{work / us:.3f}", cutlass_tflops=f"{work / ref_us:.3f}",
               speedup_vs_cutlass=f"{ref_us / us:.4f}")
    return row


def main():
    args = arguments()
    out = args.out_dir or HERE / "bench_results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out = out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out}")
    binaries = build(args, out)
    failed = False
    print(f"Warmup {args.warmup}, {args.rounds} rounds x {args.iters} GEMMs. "
          "Speedup = CUTLASS us / GEMM us (>1 is faster).")
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for shape in args.shape:
            print("\nM={} N={} K={}".format(*shape))
            print("Version      GEMM us   CUTLASS us   GEMM TF/s   CUTLASS TF/s    Speedup   Status")
            for version in range(1, 7):
                row = measure(args, out, binaries, version, shape)
                writer.writerow(row)
                f.flush()
                bad = row["status"] not in ("OK", "SKIP_K64_ONLY")
                failed |= bad
                print(f"{row['version']:<10} {row.get('gemm_us', '-'):>9} "
                      f"{row.get('cutlass_us', '-'):>12} {row.get('gemm_tflops', '-'):>11} "
                      f"{row.get('cutlass_tflops', '-'):>14} {row.get('speedup_vs_cutlass', '-'):>10}   "
                      f"{row['status']}" + (f" ({row['log']})" if bad else ""), flush=True)
    print(f"\nCSV: {out / 'results.csv'}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
