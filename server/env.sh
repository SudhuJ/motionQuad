# Source this on the server:  source ~/deform_quads/server/env.sh
# Keeps uv, its Python, its cache and the venv inside the project folder; nothing outside it is written.
export DQ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PATH="$DQ/.uv/bin:$PATH"
export UV_CACHE_DIR="$DQ/.uv/cache"
export UV_PYTHON_INSTALL_DIR="$DQ/.uv/python"
export UV_PYTHON_PREFERENCE=only-managed
export UV_PROJECT_ENVIRONMENT="$DQ/.venv"
export UV_NO_CONFIG=1
# shared machine: cap BLAS threads per process (jobs are run several at a time)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
