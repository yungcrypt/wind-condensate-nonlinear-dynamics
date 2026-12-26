#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$HOME/.cache/boltzmann_venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="python3"
fi
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

MODE="${1:---test}"

case "$MODE" in
  --test)
    echo "[Paper IV] Running automated verification test suite..."
    "$PY" -m unittest discover -s "$ROOT_DIR/tests" -p "test_*.py" -v
    ;;
  --figures)
    echo "[Paper IV] Regenerating vector PDF figures..."
    "$PY" "$ROOT_DIR/scripts/generate_paper4_figures.py"
    ;;
  --paper)
    echo "[Paper IV] Compiling LaTeX manuscript via offline Tectonic..."
    cd "$ROOT_DIR/paper"
    "$HOME/.cache/tectonic/bin/tectonic" -X compile --only-cached main.tex
    mv -f main.pdf Paper4_Nonlinear_Wind_Condensate.pdf
    echo "[Paper IV] Built: $ROOT_DIR/paper/Paper4_Nonlinear_Wind_Condensate.pdf"
    ;;
  --all)
    echo "[Paper IV] Running all 4 non-perturbative SP experiments..."
    "$PY" "$ROOT_DIR/experiments/01_ssfm_continuum_convergence_audit.py"
    "$PY" "$ROOT_DIR/experiments/02_2d_self_gravitating_bullet_merger.py"
    "$PY" "$ROOT_DIR/experiments/03_2d_el_gordo_baby_bullet_dichotomy.py"
    "$PY" "$ROOT_DIR/experiments/04_flrw_nonlinear_collapse_and_cores.py"
    "$PY" "$ROOT_DIR/scripts/generate_paper4_figures.py"
    "$PY" -m unittest discover -s "$ROOT_DIR/tests" -p "test_*.py" -v
    ;;
  *)
    echo "Usage: $0 [--test | --figures | --paper | --all]"
    exit 1
    ;;
esac
