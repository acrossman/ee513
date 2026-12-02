#!/usr/bin/env bash
# Reproduce the core results from the data committed in this repository, in one command:
#
#     bash reproduce.sh
#
# Linux or macOS with Python 3.12. The script:
#   1. creates a virtual environment (.venv) and installs the pinned libraries (requirements.txt, CPU-only PyTorch);
#   2. runs the unit tests on synthetic data with known answers, and stops if any fails;
#   3. reruns the classical-against-learned denoising comparison and the ONNX latency on the two burst crops in data/
#      (ISO 100 and ISO 6399, 16 frames each), with the committed float and int8 models, and writes outputs/reproduce_results.json.
# About 1 minute plus the library install. Set PYTHON=/path/to/python3.12 to choose the interpreter,
# or VENV_PYTHON=/path/to/env/bin/python to use an environment that already has the libraries (for example the course's).
# The full report numbers need the raw captures, which are not in the repository (see README).
set -euo pipefail
cd "$(dirname "$0")"
step() { echo; echo "=== $*"; }

step "Python environment"
if [ -n "${VENV_PYTHON:-}" ]; then
    PY="$VENV_PYTHON"
else
    PYTHON="${PYTHON:-python3}"
    if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; then
        echo "Python 3.12 is required (found: $("$PYTHON" --version 2>&1)). Install it and set PYTHON=/path/to/python3.12"
        exit 1
    fi
    [ -d .venv ] || "$PYTHON" -m venv .venv
    PY=.venv/bin/python
    "$PY" -m pip install --quiet --upgrade pip
    "$PY" -m pip install --quiet --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
fi
echo "using $("$PY" --version) at $PY"

step "Unit tests (synthetic data, known answers)"
mkdir -p outputs
if ! "$PY" -m pytest -q -p no:cacheprovider tests > outputs/tests_full.txt 2>&1; then
    tail -n 25 outputs/tests_full.txt
    echo "A unit test failed: stopping before measuring anything with that code."
    exit 1
fi
tail -n 1 outputs/tests_full.txt | tee outputs/tests.txt

step "Denoising comparison and ONNX latency on the committed burst crops"
"$PY" tools/reproduce_crops.py

echo
echo "Done: outputs/reproduce_results.json, outputs/tests.txt"
