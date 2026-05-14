#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_DIR="$ROOT/side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce"

"$ROOT/.quan/bin/python" "$ROOT/side_tasks/lunar_lander_12q_rl/pennylane_reinforce.py" \
  --episodes 500 \
  --qubits 12 \
  --depth 2 \
  --lr 1e-2 \
  --out-dir "$RUN_DIR" \
  "$@"
