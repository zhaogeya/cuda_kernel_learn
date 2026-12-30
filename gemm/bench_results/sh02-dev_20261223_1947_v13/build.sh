set -eo pipefail
export PATH=/usr/local/cuda/bin:$PATH
sha256sum -c sha256.txt
flags=(-O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a --expt-relaxed-constexpr -Xptxas=-v)
nvcc "${flags[@]}" -Iinclude -Itools/util/include -c bench_v13.cu -o bench.o > build-cutlass.log 2>&1 &
pid=$!
for p in 4 5 6; do
 echo "BUILD P$p"
 sed "s/constexpr uint32_t Pipeline = 4;/constexpr uint32_t Pipeline = $p;/" gemm_v13.cu > v13_p$p.cu
 grep 'uint32_t Pipeline =' v13_p$p.cu
 nvcc "${flags[@]}" -Dlaunch_gemm_v10=launch_candidate -c v13_p$p.cu -o p$p.o
 cuobjdump --dump-sass p$p.o > p$p.sass
done
wait "$pid" || { tail -35 build-cutlass.log; exit 1; }
for p in 4 5 6; do
 nvcc "${flags[@]}" p$p.o bench.o -L/usr/local/cuda/lib64/stubs -lcuda -o p$p
done
sha256sum p*.sass > sass.sha256
echo BUILD_OK
