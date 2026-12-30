set -eo pipefail
export PATH=/usr/local/cuda/bin:$PATH
gpu() { nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv; }
gpu
rep=0
for order in '4 5 6' '6 5 4' '5 6 4' '4 6 5' '6 4 5' '5 4 6'; do
 rep=$((rep+1))
 for k in 64 192 256 4096; do
  for p in $order; do
   echo "CASE $p $rep 4096 4096 $k 10 100 5"
   timeout -k 3 40 stdbuf -oL ./p$p 4096 4096 "$k" 10 100 5
  done
 done
done
gpu
echo TESTS_COMPLETE
