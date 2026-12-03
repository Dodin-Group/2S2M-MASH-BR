#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PYTHON_EXE="${PYTHON_EXE:-python3}"
JULIA="${JULIA_EXE:-julia}"
exec /usr/bin/caffeinate -i -s "$JULIA" --project=. run.jl "$@"
