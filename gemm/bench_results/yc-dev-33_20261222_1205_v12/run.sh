set -eo pipefail
cd /tmp/bench-v12-54459d
nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv
for rep in 1 2 3 4 5 6; do
 for depth in 64 192 256 4096; do
  echo "CASE $rep 4096 4096 $depth 10 100 5"
  timeout -k 3 40 stdbuf -oL ./v12 4096 4096 "$depth" 10 100 5
 done
done
nvidia-smi --query-gpu=name,uuid,memory.used,utilization.gpu,temperature.gpu,clocks.sm --format=csv
echo TESTS_COMPLETE
