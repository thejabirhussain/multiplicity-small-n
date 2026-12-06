#!/bin/zsh
# Full E3 on both pools, sharded across cores. Output is byte-equivalent to an
# unsharded run (SHARD-VERIFICATION.txt). One BLAS thread per worker so the
# workers do not fight each other for the same cores.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
N=${N:-8}
PY=.venv/bin/python
mkdir -p logs results/shards

for POOL in mixed single; do
  FLAG=""; [[ $POOL == single ]] && FLAG="--single-family"
  echo "=== $POOL pool, $N shards, started $(date '+%H:%M:%S') ==="
  for i in $(seq 0 $((N-1))); do
    $PY src/e3.py $FLAG --shard $i/$N > logs/e3_${POOL}_$i.log 2>&1 &
  done
  wait
  echo "=== $POOL shards done $(date '+%H:%M:%S'), merging ==="
  $PY src/merge_shards.py --pool $POOL --n-shards $N
done

echo "=== analysis $(date '+%H:%M:%S') ==="
$PY src/analyse_e3.py | tee logs/E3-RESULT.txt
echo "=== ALL DONE $(date '+%H:%M:%S') ==="
