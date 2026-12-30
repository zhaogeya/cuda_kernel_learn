set -eo pipefail
gpu() { nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv; }
gpu
for rep in 1 2 3 4 5 6; do
 if ((rep%2)); then order='4 6 4t4 6t4'; else order='6t4 4t4 6 4'; fi
 for k in 64 192 256 4096; do
  for p in $order; do
   echo "CASE $p $rep 4096 4096 $k 10 100 5"
   timeout -k 3 40 stdbuf -oL ./p$p 4096 4096 "$k" 10 100 5 || { status=$?; if [ "$status" != 2 ]; then exit "$status"; fi; }
  done
 done
done
gpu
echo TESTS_COMPLETE
