set -eo pipefail
umask 077
mkdir /tmp/bench-v11-f528a0
cd /tmp/bench-v11-f528a0
tar --no-same-owner -xzf -
sha256sum -c sha256.txt
export PATH=/usr/local/cuda/bin:$PATH
flags=(-O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a --expt-relaxed-constexpr -Xptxas=-v)
nvcc "${flags[@]}" -Dlaunch_gemm_v10=launch_candidate -c gemm_v11.cu -o v11.o
cuobjdump --dump-sass v11.o > v11.sass
for op in STS.128 STS.64 STS.U16 LDL STL; do echo "$op $(grep -Fc "$op " v11.sass || true)"; done
nvcc "${flags[@]}" -Iinclude -Itools/util/include -c bench_v11.cu -o bench.o > build-cutlass.log 2>&1 || { tail -35 build-cutlass.log; exit 1; }
nvcc "${flags[@]}" v11.o bench.o -L/usr/local/cuda/lib64/stubs -lcuda -o v11
echo BUILD_OK
