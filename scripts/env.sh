# Source me:  source scripts/env.sh
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$_ROOT/.venv/bin/activate" ] && source "$_ROOT/.venv/bin/activate"
unset _ROOT
