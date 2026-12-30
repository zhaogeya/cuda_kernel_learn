set -eo pipefail
export PATH=/usr/local/cuda/bin:$PATH
sha256sum -c inputs.sha256
nvcc --version
nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm,driver_version --format=csv
nvidia-smi --query-gpu=name --format=csv,noheader |grep 'B300'
flags=(-O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a --expt-relaxed-constexpr -Xptxas=-v)
nvcc "${flags[@]}" -Iinclude -Itools/util/include -c bench_v14.cu -o bench.o > build-cutlass.log 2>&1 &
pid=$!
for p in 4 6; do
 src=gemm_v14.cu
 if [ "$p" = 6 ]; then src=v14_p6.cu; fi
 echo "BUILD P$p"
 nvcc "${flags[@]}" -Dlaunch_gemm_v10=launch_candidate -c "$src" -o p$p.o
 cuobjdump --dump-sass p$p.o > p$p.sass
done
wait "$pid" || { tail -35 build-cutlass.log; exit 1; }
for p in 4 6; do nvcc "${flags[@]}" p$p.o bench.o -L/usr/local/cuda/lib64/stubs -lcuda -o p$p;done
sha256sum p4.sass p6.sass > sass.sha256
echo BUILD_OK
