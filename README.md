# LunarLanderQ

Quantum reinforcement learning experiments for `LunarLander-v3` using
PennyLane, PyTorch, Gymnasium, and NoiseRL package.

The current result is the v2 QAS policy: a sparse 12-qubit circuit architecture
found by Quantum Architecture Search, then trained with REINFORCE. The v1 dense
ansatz is kept as a baseline for comparison.

## Files

| File | Purpose |
| --- | --- |
| `qas_pennylane_reinforce.py` | Runs the QAS loop that searches for a sparse circuit topology. |
| `v2_pennylane_reinforce.py` | Trains the fixed QAS-derived v2 LunarLander policy. |
| `pennylane_reinforce.py` | Trains the v1 dense ansatz baseline. |
| `evaluate_pennylane.py` | Evaluates a saved v1 or v2 checkpoint. |
| `compare_v1_v2_best.py` | Finds and compares the best saved v1 and v2 checkpoints. |
| `compare_v1_v2.py` | Compares fixed v1 and v2 checkpoint paths. |
| `run_hybrid_reinforce.sh` | Shell wrapper for v1 baseline training. |
| `run_peak_search.sh` | Shell wrapper for a short v1 resume run from `policy_450.pth`. |
| `requirements.txt` | Python package requirements for this side task. |
| `QAS_ANALYSIS.md` | Main v2 QAS methodology and results write-up. |
| `HYBRID_ARCHITECTURE.md` | Historical v1 architecture notes. |
| `CONCLUSION.md` | Historical v1 experiment conclusion. |

## Setup

Run from the parent repository root:

```bash
cd /home/ubuntu/Capstone/capstone-main
source .quan/bin/activate
python -m pip install -r side_tasks/lunar_lander_12q_rl/requirements.txt
```

Use `--cuda` on training or evaluation commands only when the local PyTorch and
PennyLane install can access CUDA.

## Run QAS v2

Search for a circuit architecture:

```bash
.quan/bin/python side_tasks/lunar_lander_12q_rl/qas_pennylane_reinforce.py \
  --episodes 50
```

Train the fixed v2 policy:

```bash
.quan/bin/python side_tasks/lunar_lander_12q_rl/v2_pennylane_reinforce.py \
  --episodes 1000 \
  --out-dir side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce_v2
```

Evaluate the saved v2 policy:

```bash
.quan/bin/python side_tasks/lunar_lander_12q_rl/evaluate_pennylane.py \
  --model-path side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce_v2/policy_final.pth \
  --episodes 10 \
  --seed 20260504
```

Add `--render` to the evaluation command to watch live rollouts.

## Run V1 Baseline

Train the dense ansatz baseline:

```bash
./side_tasks/lunar_lander_12q_rl/run_hybrid_reinforce.sh
```

Resume from the saved v1 `policy_450.pth` checkpoint:

```bash
./side_tasks/lunar_lander_12q_rl/run_peak_search.sh
```

Evaluate a v1 checkpoint:

```bash
.quan/bin/python side_tasks/lunar_lander_12q_rl/evaluate_pennylane.py \
  --model-path side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce/policy_450.pth \
  --episodes 10 \
  --seed 20260504
```

## Compare V1 and V2

```bash
.quan/bin/python side_tasks/lunar_lander_12q_rl/compare_v1_v2_best.py \
  --episodes 10
```

This scans `runs/hybrid_reinforce/` and `runs/hybrid_reinforce_v2/`, then
evaluates the best checkpoint from each run on the same seeds.

## Notes

- Current trained checkpoints live under `runs/hybrid_reinforce/` and
  `runs/hybrid_reinforce_v2/`.
- The evaluator loads the v2 policy when the checkpoint path contains `v2`.
- Generated runs, checkpoints, caches, and local artifacts are ignored by
  `.gitignore` for future work.
