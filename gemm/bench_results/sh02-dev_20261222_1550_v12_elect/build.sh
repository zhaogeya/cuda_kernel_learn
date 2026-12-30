set -eo pipefail
cd /tmp/bench-v12-23b9ce
sha256sum -c sha256.txt
export PATH=/usr/local/cuda/bin:$PATH
flags=(-O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a --expt-relaxed-constexpr -Xptxas=-v)
inc=(-Iinclude -Itools/util/include)
nvcc "${flags[@]}" -Dlaunch_gemm_v10=launch_candidate -c gemm_v12.cu -o v12.o
cuobjdump --dump-sass v12.o > v12.sass
nvcc "${flags[@]}" -lineinfo "${inc[@]}" trace/trace.cu -L/usr/local/cuda/lib64/stubs -lcuda -o trace_v12 > trace-build.log 2>&1 &
trace_pid=$!
nvcc "${flags[@]}" "${inc[@]}" -c bench_v12.cu -o bench.o > build-cutlass.log 2>&1 || { tail -35 build-cutlass.log; exit 1; }
nvcc "${flags[@]}" v12.o bench.o -L/usr/local/cuda/lib64/stubs -lcuda -o v12
echo BUILD_OK
if wait "$trace_pid"; then echo TRACE_OK; else head -35 trace-build.log; fi
nvcc "${flags[@]}" -Dlaunch_gemm_v10=launch_candidate -c control.cu -o control.o
cuobjdump --dump-sass control.o > control.sass
nvcc "${flags[@]}" control.o bench.o -L/usr/local/cuda/lib64/stubs -lcuda -o control
echo CONTROL_OK
