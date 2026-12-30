set -eo pipefail
gpu() { nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv; }
gpu
for rep in 1 2 3 4 5 6; do
 for k in 64 192 256 4096; do
   echo "CASE P6T4 $rep 4096 4096 $k 10 100 5"
   timeout -k 3 40 stdbuf -oL ./p6t4 4096 4096 "$k" 10 100 5
 done
done
gpu
echo TESTS_COMPLETE
