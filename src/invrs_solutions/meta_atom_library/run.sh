#!/usr/bin/env bash
# Run a module of this package in an ephemeral, thread-capped environment.
# Usage: src/invrs_solutions/meta_atom_library/run.sh optimize --help
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
module="$1"
shift
export OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
# Compilation dominates short runs, so reuse compiled programs between processes.
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-${TMPDIR:-/tmp}/invrs_meta_atom_library_jax}"
export PYTHONPATH="$here/../..${PYTHONPATH:+:$PYTHONPATH}"
exec uv run --no-project --python 3.12 \
  --with invrs_gym==1.6.2 --with invrs_opt==0.12.1 --with imageruler --with matplotlib \
  python -m "invrs_solutions.meta_atom_library.$module" "$@"
