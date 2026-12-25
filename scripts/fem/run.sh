#!/usr/bin/env bash
# Finite-element cross-check of the ceviche designs, on Linux and the CPU:
#   bash scripts/fem/run.sh
# Writes results/fem_check/. Stops with an error if the tests or the smoke checks fail.
# Other designs: DESIGNS="ceviche_wdm=<folder with params_binary.npz> ..." RECORDS="--record ..."
set -euo pipefail
cd "$(dirname "$0")/../.."

export NPROC=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export NGS_NUM_THREADS=1  # Otherwise NGSolve starts a busy thread for every core of the host.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
WORKERS=${WORKERS:-1}  # Each needs about 5 GB of memory.

uv sync --quiet --frozen --python 3.12
# On Debian and Ubuntu, NGSolve also needs the packages libgfortran5 and libgomp1.
uv pip install --quiet --python .venv/bin/python -r scripts/fem/requirements.txt
# Downloads a database once; parallel first imports collide.
.venv/bin/python -W ignore -c "import invrs_gym"
.venv/bin/python -c "import ngsolve"  # Fails here, not in a test, if a library is missing.

OUTPUT=results/fem_check
mkdir -p "$OUTPUT"
# FEM_REQUIRED turns a missing NGSolve into a failure instead of a skipped test.
FEM_REQUIRED=1 .venv/bin/python -W ignore -m pytest -q tests/test_fem_check.py

if [ -z "${DESIGNS:-}" ]; then
  DESIGNS="ceviche_waveguide_bend=results/ceviche/ceviche_waveguide_bend"
  DESIGNS="$DESIGNS ceviche_power_splitter=results/ceviche/ceviche_power_splitter"
  RECORDS="--record ceviche_waveguide_bend=0.6548 --record ceviche_power_splitter=0.0090"
fi
# shellcheck disable=SC2086
.venv/bin/python -W ignore scripts/fem/fem_check.py --output "$OUTPUT" --workers "$WORKERS" \
  ${RECORDS:-} $DESIGNS
