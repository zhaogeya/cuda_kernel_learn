set -eo pipefail
export PATH=/usr/local/cuda/bin:$PATH
sha256sum -c inputs.sha256
nvcc --version
nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,clocks.sm,driver_version --format=csv
flags=(-O3 -std=c++17 -gencode=arch=compute_103a,code=sm_103a --expt-relaxed-constexpr -Xptxas=-v)
nvcc "${flags[@]}" -Iinclude -Itools/util/include -c driver.cu -o driver.o > driver.log 2>&1 &
pid=$!
for k in waits timeline; do
 nvcc "${flags[@]}" -lineinfo -c $k.cu -o $k.o
 cuobjdump --dump-sass $k.o > $k.sass
done
wait "$pid" || { tail -35 driver.log; exit 1; }
for k in waits timeline; do
 nvcc "${flags[@]}" $k.o driver.o -L/usr/local/cuda/lib64/stubs -lcuda -o $k
done
for i in 1 2 3 4 5; do
 echo "waits $i"
 timeout -k 3 45 ./waits 4096 4096 4096 10 100 5 waits_$i.csv
done
echo "timeline 1"
timeout -k 3 45 ./timeline 4096 4096 4096 10 100 5 k4096_cta0_run1.csv
sha256sum *.csv *.sass > outputs.sha256
echo DONE
