set -eo pipefail
cd /tmp/bench-v12-23b9ce
nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv
for rep in 1 2 3 4 5 6; do
 if ((rep%2)); then order="control v12"; else order="v12 control"; fi
 for depth in 64 192 256 4096; do
  for kernel in $order; do
   echo "CASE $kernel $rep 4096 4096 $depth 10 100 5"
   timeout -k 3 40 stdbuf -oL ./$kernel 4096 4096 "$depth" 10 100 5
  done
 done
done
nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv
echo TESTS_COMPLETE
