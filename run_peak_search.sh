#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE_RUN_DIR="$ROOT/side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce"
PEAK_RUN_DIR="$ROOT/side_tasks/lunar_lander_12q_rl/runs/hybrid_peak_search"

"$ROOT/.quan/bin/python" "$ROOT/side_tasks/lunar_lander_12q_rl/pennylane_reinforce.py" \
  --episodes 50 \
  --start-episode 450 \
  --checkpoint-every 5 \
  --qubits 12 \
  --depth 2 \
  --lr 1e-2 \
  --resume-from "$BASE_RUN_DIR/policy_450.pth" \
  --out-dir "$PEAK_RUN_DIR" \
  "$@"
