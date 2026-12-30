set -eo pipefail
export PATH=/usr/local/cuda/bin:$PATH
sha256sum -c inputs.sha256
nvcc --version
nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm,driver_version --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader |grep 'B300'
flags=(-O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a --expt-relaxed-constexpr -Xptxas=-v)
nvcc "${flags[@]}" -Iinclude -Itools/util/include -c bench_v13.cu -o bench.o > build-cutlass.log 2>&1 &
pid=$!
nvcc "${flags[@]}" -Dlaunch_gemm_v10=launch_candidate -c v13_p6_t4.cu -o p6t4.o
cuobjdump --dump-sass p6t4.o > p6t4.sass
wait "$pid" || { tail -35 build-cutlass.log; exit 1; }
nvcc "${flags[@]}" p6t4.o bench.o -L/usr/local/cuda/lib64/stubs -lcuda -o p6t4
sha256sum p6t4.sass > sass.sha256
echo BUILD_OK
