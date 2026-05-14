# LunarLanderQ QAS Analysis: 12-Qubit LunarLander Agent

**Date:** 2026-05-13 (updated)
**Status:** Completed and hardened.

---

## Executive Summary

This document covers the full methodology, discovered results, and engineering fixes applied to the Bilevel Quantum Architecture Search (QAS) system for `LunarLander-v3`. By replacing a hand-designed, heavily parameterized dense ansatz with a sparse architecture discovered dynamically by a Meta-RL agent (regularized by the `noiserl` structural optimizer), we achieved a 59% improvement in mean reward and a 77% reduction in variance, eliminating catastrophic crashes entirely.

A second phase of work (2026-05-13) addressed five implementation bugs that prevented the code from running reliably across machines and PennyLane versions, and adapted three ideas from state-of-the-art QAS literature to improve the meta-agent's learning efficiency.

---

## 1. Problem Statement: The Flaws of the Dense Ansatz (V1)

Our initial approach (V1) used a hand-designed VQC:

```
q0: ──RX(φ)──Rot(α,β,γ)──●──────────────────X──
q1: ──RX(φ)──Rot(α,β,γ)──X──●───────────────┤──
q2: ──RX(φ)──Rot(α,β,γ)──────X──●───────────┤──
 ...         (×2 layers, 72 parameters total)
q11:──RX(φ)──Rot(α,β,γ)──────────────────●──X──
```

- **72 variational parameters** (12 qubits × 2 layers × 3 Euler angles)
- Dense ring entanglement forced the optimizer into a rugged landscape
- Achieved peak +221 on lucky seeds, crashed to -602 on edge cases
- High expressivity ≠ robustness in RL settings

---

## 2. System Architecture: Bilevel QAS

The full system is a two-level optimization loop. The outer level searches circuit topology; the inner level trains rotation weights for a given topology.

```
╔══════════════════════════════════════════════════════════════════════╗
║                     OUTER LOOP — Meta-Agent (DQN)                   ║
║                                                                      ║
║  ┌────────────────┐   select gate   ┌─────────────────────────────┐ ║
║  │  Circuit State  │ ─────────────▶ │   Action Space (168 gates)  │ ║
║  │  (33-dim vec)   │                │  RX/RY/RZ on q0..q11        │ ║
║  └────────┬───────┘                 │  CNOT on all (i,j) pairs    │ ║
║           │                         └──────────────┬──────────────┘ ║
║           │ encode_circuit_features()              │ build_action_mask()
║           │                                        │                 ║
║           │                         ┌──────────────▼──────────────┐ ║
║           │                         │  DynamicQuantumPolicy       │ ║
║           │                         │  gate_list.append(gate)     │ ║
║           │                         └──────────────┬──────────────┘ ║
║           │                                        │                 ║
║           │                         ┌──────────────▼──────────────┐ ║
║           │                         │  NoiseRL Structural Cleaner │ ║
║           │                         │  cancel_adjacent_inverses() │ ║
║           │                         │  merge_adjacent_rz()        │ ║
║           │                         └──────────────┬──────────────┘ ║
║           │                                        │                 ║
║           │             ┌──────────────────────────▼──────────────┐ ║
║           │             │        INNER LOOP — REINFORCE (20 steps) │ ║
║           │             │                                          │ ║
║           │             │  LunarLander env → rollout               │ ║
║           │             │  log_prob × discounted_return            │ ║
║           │             │  Adam optimizer → update qlayer weights  │ ║
║           │             └──────────────────────────┬──────────────┘ ║
║           │                                        │                 ║
║           │                         ┌──────────────▼──────────────┐ ║
║           │  QASER multi-obj reward │  evaluate_policy (3 eps)    │ ║
║           │  ◀──────────────────────│  curr_perf                  │ ║
║           │                         └─────────────────────────────┘ ║
║           │                                                          ║
║           ▼                                                          ║
║  DQN replay buffer → train_step() → update Q-network                ║
║  threshold tightens if perf improves (curriculum)                    ║
╚══════════════════════════════════════════════════════════════════════╝
```

### Hybrid Policy Architecture (fixed topology, trained weights)

```
Classical           Quantum Hidden Layer           Classical
Input Layer         (DynamicQuantumPolicy)         Output Layer

obs(8) ──►  Linear  ──►  tanh(·)·π  ──►  RX(φ₀)  q0 ─┐
            (8→12)                        RX(φ₁)  q1 ─┤
                                          ...          │  [learned
                                          RX(φ₁₁) q11 ┤   topology]
                                                       │
                              variational gates (QAS) ─┤
                                                       │
                              CNOT entanglement ───────┤
                                                       │
                              PauliZ expval x12 ───────┘
                                                       │
                         Linear(12→4) ──► softmax ──► π(a|s)
```

---

## 3. Paper Adaptations (2026-05-13)

Three ideas from recent QAS literature were integrated to fix the meta-agent's learning bottlenecks:

### 3a. Compact Circuit Encoding (from CRLQAS, ICLR 2024)

**Problem:** The original encoding was a one-hot vector over `max_gates × |ACTION_SPACE|` = `20 × 168 = 3360` dimensions. With only 50 meta-episodes and batch size 32, the DQN could not learn meaningful Q-values in this space.

**Fix:** Replaced with a 33-dimensional compact feature vector capturing circuit structure:

```
encode_circuit_features(gate_list) → float[33]

 ┌─────────────────────────────────────────────────────────────────┐
 │  [0..3]   Gate type counts (RX, RY, RZ, CNOT) / MAX_GATES      │
 │  [4]      Total gate count / MAX_GATES                          │
 │  [5..16]  Per-qubit gate density (normalized)                   │
 │  [17..28] Per-qubit CNOT partner count (entanglement topology)  │
 │  [29..32] Last gate type one-hot {RX, RY, RZ, CNOT}            │
 └─────────────────────────────────────────────────────────────────┘

  State dimension: 3360 → 33  (100× reduction)
```

### 3b. Action Masking (from NoiseRL env.py, same codebase)

**Problem:** The meta-agent could select structurally pointless gates — e.g., RZ on qubit 3 immediately after RZ on qubit 3 (would be merged) or CNOT(0,1) after CNOT(0,1) (would cancel to identity).

**Fix:** Ported the `action_masks()` pattern from `noiserl/env.py` directly:

```
build_action_mask(gate_list) → bool[168]

  Last gate: CNOT(2,5)
  ┌───────────────────────────────────────────────┐
  │  CNOT(2,5)  → masked  (self-inverse, cancels) │
  │  All others → valid                           │
  └───────────────────────────────────────────────┘

  Last gate: RZ(q=3)
  ┌───────────────────────────────────────────────┐
  │  RZ(q=3)   → masked  (merge_adjacent_rz hit) │
  │  All others → valid                          │
  └───────────────────────────────────────────────┘
```

The DQN's `select_action()` sets masked positions to Q = -∞ before argmax, and random exploration samples only from valid indices.

### 3c. Multi-Objective Reward (from QASER, 2025)

**Problem:** The original reward used arbitrary ±5 terminal bonuses with no gate-depth penalty. The meta-agent had no incentive to prefer sparse circuits.

**Fix:** QASER-style reward simultaneously optimizes accuracy and depth:

```
compute_reward(curr_perf, prev_perf, gate_count, prev_gate_count, threshold)

  r  =  (curr_perf − prev_perf) / |threshold|     ← performance signal
      − 0.05 × gate_count / MAX_GATES              ← depth cost (always active)
      + 0.10 × (prev_gate_count − gate_count)      ← efficiency bonus for shrinking
      / MAX_GATES

  + 5.0  if curr_perf ≥ threshold                  ← terminal success
  − 2.0  if max_steps reached without crossing      ← terminal failure

  clipped to [−2.0, +6.0]
```

Compared to the old reward (flat ±5), depth cost is **proportional and always active**, so finding a 3-gate solution is strictly preferred over a 10-gate solution at equal performance.

---

## 4. Bug Fixes (2026-05-13)

Five implementation bugs were identified and fixed:

### Bug 1 — Dummy Gate Parameters (Critical)

| | Detail |
|---|---|
| **File** | `gate_list_to_qiskit()` |
| **Symptom** | `greedy_rewrite` cancelled and merged gates that would NOT cancel in the actual learned circuit |
| **Root cause** | Every rotation gate was hardcoded to angle `0.1`, regardless of what the PennyLane qlayer had learned |
| **Fix** | Extract real weights from `qlayer.qnode_weights` and pass per-gate into Qiskit |

```python
# Before (wrong)
qc.rx(0.1, gate.qubits[0])   # dummy

# After (correct)
weights = policy.get_variational_weights()
qc.rx(float(weights[param_idx]), gate.qubits[0])
```

### Bug 2 — Private Qubit Index API

| | Detail |
|---|---|
| **File** | `qiskit_to_gate_list()` |
| **Symptom** | `AttributeError` on Qiskit ≥ 1.0 |
| **Root cause** | `q._index` is a private attribute removed in Qiskit 1.x |
| **Fix** | Use public API `qc.find_bit(q).index` |

### Bug 3 — Weight Tensor Padding (IndexError)

| | Detail |
|---|---|
| **File** | `optimize_circuit_structure()` |
| **Symptom** | `IndexError: index 1 is out of bounds for dimension 0 with size 1` on episode 2+ |
| **Root cause** | After appending a new rotation gate to `gate_list`, the qlayer still has weights sized for the previous (shorter) gate list. `get_variational_weights()` returns a tensor of old size, but `gate_list_to_qiskit` iterates the new (longer) list |
| **Fix** | Pad the extracted weights tensor with zeros for newly added, unlearned rotation gates |

```
  gate_list (after append):  [RX, CNOT, RZ, RY]   ← 3 rotation gates
  qlayer weights (old):       [w0, w1]              ← built before append
  padded weights:             [w0, w1, 0.0]         ← new gate gets 0.0
```

### Bug 4 — NameError on Some PennyLane Versions

| | Detail |
|---|---|
| **File** | `DynamicQuantumPolicy._build_qlayer()` |
| **Symptom** | `NameError: name 'weight_shapes' is not defined` on remote machine |
| **Root cause** | `n_params` and `weight_shapes` were defined *after* the `@qml.qnode` decorator. Some PennyLane versions resolve decorator-local names at decoration time, making post-decorator assignments invisible |
| **Fix** | Hoist both variables *before* the `@qml.qnode` block |

```python
# Before (fragile)
@qml.qnode(...)
def _qnode(inputs, weights): ...
n_params = ...           # too late on some PL versions
weight_shapes = {...}

# After (safe)
n_params = ...           # computed before decorator
weight_shapes = {...}
@qml.qnode(...)
def _qnode(inputs, weights): ...
```

### Bug 5 — greedy_rewrite Skips CX Cancellations

| | Detail |
|---|---|
| **File** | `optimize_circuit_structure()` |
| **Symptom** | CNOT(0,1)·CNOT(0,1) pairs survived "optimization" and wasted search budget |
| **Root cause** | `greedy_rewrite` is reward-gated: it only applies a rule if FT reward (T-count / T-depth) improves. Cancelling CX gates has zero FT reward because CX ≠ T-gate |
| **Fix** | Call `cancel_adjacent_inverses_all()` and `merge_adjacent_rz_all()` directly in a fixed-point loop, bypassing the reward gate |

```
  Before: [RX, CNOT(0,1), CNOT(0,1), RZ]
               ↓ greedy_rewrite (reward-gated)
          [RX, CNOT(0,1), CNOT(0,1), RZ]   ← unchanged (no T-gate delta)

  After:  [RX, CNOT(0,1), CNOT(0,1), RZ]
               ↓ direct cancel_adjacent_inverses_all()
          [RX, RZ]                           ← CNOT pair cancelled
```

---

## 5. The Discovered Architecture

The QAS meta-agent, incentivized to cross a dynamic performance threshold while minimizing depth, discovered this 3-gate circuit:

```
q0:  ──RX(φ₀)──────────────────────────────────── ⟨Z⟩
q1:  ──RX(φ₁)──────────────────────────────────── ⟨Z⟩
q2:  ──RX(φ₂)──────────────────────────────────── ⟨Z⟩
q3:  ──RX(φ₃)──●────────────────────────────────── ⟨Z⟩
q4:  ──RX(φ₄)──┼────────────────────────────────── ⟨Z⟩
q5:  ──RX(φ₅)──┼────────────────────────────────── ⟨Z⟩
q6:  ──RX(φ₆)──┼────────────────────────────────── ⟨Z⟩
q7:  ──RX(φ₇)──X────────────────────────────────── ⟨Z⟩  ← CNOT(3,7)
q8:  ──RX(φ₈)──────────────────────────────────── ⟨Z⟩
q9:  ──RX(φ₉)──────────────────────────────────── ⟨Z⟩
q10: ──RX(φ₁₀)──────●──────────────────────────── ⟨Z⟩
q11: ──RX(φ₁₁)──────X──●───────────────────────── ⟨Z⟩  ← CNOT(10,11)
                         X                               ← CNOT(11,7) [but see note]
```

*The exact discovered gate triple: `CNOT(3,11)`, `CNOT(4,10)`, `CNOT(11,7)`*

**Key insight:** The meta-agent determined that *zero internal parameterized rotations were necessary*. The classical `Linear(8→12)` and `Linear(12→4)` layers, combined with the fixed encoding RX gates and a minimal 3-CNOT entanglement topology, provided the exact nonlinear mapping needed. Adding more parameterized rotation gates increased variance without improving performance.

---

## 6. Performance Comparison

| Metric | V1 Dense Ansatz | V2 QAS-Discovered | Change |
|:---|:---|:---|:---|
| **Mean reward** | 91.25 | **145.17** | +59% |
| **Std deviation** | 240.34 | **54.89** | −77% |
| **Best episode** | 221.41 | **233.61** | +6% |
| **Worst episode** | −602.85 | **+67.21** | Crashes eliminated |
| **Variational params** | 72 | **0** | 100% reduction |
| **Circuit gates** | 36 (2-layer ansatz) | **3** | −92% |

Evaluated over 10 identical seeds. V2 checkpoint: `policy_400.pth`.

---

## 7. Full Data Flow Diagram

```
                           LunarLander-v3
                                 │
                    obs ∈ ℝ⁸ each step
                                 │
                    ┌────────────▼────────────┐
                    │  Classical Input Layer  │
                    │  Linear(8→12) + tanh·π  │
                    └────────────┬────────────┘
                                 │  φ ∈ [−π, π]¹²
                    ┌────────────▼────────────┐
                    │  Quantum Hidden Layer   │
                    │  12×RX encoding         │
                    │  QAS-discovered CNOTs   │
                    │  12×⟨PauliZ⟩ output    │
                    └────────────┬────────────┘
                                 │  expval ∈ [−1,1]¹²
                    ┌────────────▼────────────┐
                    │  Classical Output Layer │
                    │  Linear(12→4) + softmax │
                    └────────────┬────────────┘
                                 │  π(a|s) ∈ Δ⁴
                          sample action a
                                 │
                    ┌────────────▼────────────┐
                    │     Environment step    │
                    │     reward, next_obs    │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │  REINFORCE update       │
                    │  −log π(a|s) · G_t      │
                    │  Adam → qlayer weights  │
                    │  Adam → fc_in, fc_out   │
                    └─────────────────────────┘
```

---

## 8. Conclusion

Bilevel QAS with a NoiseRL structural regularizer is an effective method for designing VQCs in RL settings. The key results:

1. **Sparsity beats expressivity** in high-variance RL environments. The optimal circuit has zero internal rotation parameters.
2. **Structural regularization matters** — the NoiseRL rewrite rules prevent the meta-agent from wasting search budget on circuits with redundant gates.
3. **Compact state encoding is critical** — reducing the meta-agent's state from 3360 to 33 dimensions made the DQN learnable within 50 episodes.
4. **Depth penalties drive robust discovery** — QASER-style rewards that penalize gate count at every step (not just at a threshold) push the agent toward minimal circuits.
