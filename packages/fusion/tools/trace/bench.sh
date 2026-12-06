#!/bin/bash
# fio_trace benchmark against Fusion-IO 1.x's trace.
#
# usage: bench.sh <fio_trace> <1.x trace> <C1.h5>
#   NP        MPI ranks of the CPU runs (1.x and wrapped), one thread each;
#             default: all cores
#   LINES     field-line counts; default: "4000 40000"
#   TRANSITS  toroidal transits; default: 20
#   STEPS     steps per transit; default: 100
# Run it from an empty directory: each case writes its outputs to its own
# subdirectory. The native runs are one process: on the GPU of a CUDA build,
# on OMP_NUM_THREADS threads (default: all cores) of an OpenMP build.
set -euo pipefail
if [ $# -ne 3 ]; then
  sed -n '2,12p' "$0"
  exit 1
fi
FIO=$(realpath "$1")
TRACE=$(realpath "$2")
DATA=$(realpath "$3")
NP=${NP:-$(nproc)}
STEPS=${STEPS:-100}
TRANSITS=${TRANSITS:-20}

# run <label> <command...>: the wall time and fio_trace's phase timings
run() {
  local label=$1
  shift
  mkdir -p "$label"
  local start end
  start=$(date +%s%N)
  (cd "$label" && "$@" > stdout 2> stderr) || echo "$label failed: see $label/stderr"
  end=$(date +%s%N)
  awk -v l="$label" -v ns="$((end - start))" \
    'BEGIN { printf "%-24s %8.2f s wall\n", l, ns / 1e9 }'
  grep -h 'rank 0:' "$label/stderr" | sed 's/^/    /' || true
}

for p in ${LINES:-4000 40000}; do
  # seeds from R = 1.5 to 2.5, inside the example's mesh (it ends at R ~ 2.94)
  dR=$(awk -v p="$p" 'BEGIN { printf "%.10g", 1.0 / p }')
  A=(-m3dc1 "$DATA" -R0 1.5 -Z0 0 -dR "$dR" -p "$p" -t "$TRANSITS" -s "$STEPS")
  echo "=== $p lines, $TRANSITS transits of $STEPS steps; $NP ranks for the CPU runs"
  # one OpenMP thread per rank: more oversubscribe the cores
  run "1x-np$NP-$p" env OMP_NUM_THREADS=1 mpirun -np "$NP" "$TRACE" "${A[@]}"
  run "wrapped-np$NP-$p" env OMP_NUM_THREADS=1 \
    mpirun -np "$NP" "$FIO" "${A[@]}" -timing
  run "native-$p" "$FIO" "${A[@]}" -native -timing
  run "native-omegah-$p" env PCMS_FUSION_NATIVE_SEARCH=omega_h \
    "$FIO" "${A[@]}" -native -timing
done
