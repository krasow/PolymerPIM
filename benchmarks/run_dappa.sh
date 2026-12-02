#!/usr/bin/env bash
# Runs only the DaPPA ports; rows land in the main suite's results/runs.csv.

set -euo pipefail

dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

"${dir}/run.sh" --resume --default-params --variant dappa \
    elementwise hist red linreg knn kmeans vector_search "$@"
