#!/usr/bin/env bash
# Prepare the same editable checkout for tests and benchmarks.
set -euo pipefail
cd "$GITHUB_WORKSPACE"
git submodule update --init --recursive
uv sync --locked --python 3.12 --extra anysplat
./scripts/download_model_weights.sh
