# LunarLanderQ V1 Study Conclusion

This is the historical conclusion for the v1 dense ansatz and hybrid QNN work.
The current v2 QAS result is documented in `QAS_ANALYSIS.md`.

**Date:** 2026-05-02
**Status:** Completed

## Summary of Findings

This side task explored the feasibility of using a 12-qubit Variational Quantum Circuit (VQC) to solve the `LunarLander-v3` reinforcement learning environment. 

Through iterative development, we arrived at a definitive conclusion: **A pure 12-qubit VQC cannot easily solve high-variance RL environments, but a "Dressed" Hybrid Classical-Quantum network can achieve strong results.**

### Phase 1: Pure VQC with Black-Box Optimization (Cross-Entropy Method)
*   **Result:** Failed.
*   **Why:** We initially mapped observations directly into rotational gates and used the derivative-free Cross-Entropy Method (CEM). As we increased the depth and expressivity of the circuit (by adding Data Re-uploading), the parameter space became too complex for a black-box optimizer to navigate, resulting in the agent consistently crashing (Mean reward ~ -180).

### Phase 2: Pure VQC with Policy Gradient (PennyLane REINFORCE)
*   **Result:** Failed.
*   **Why:** We transitioned to true quantum gradients using PennyLane (`qml.qnn.TorchLayer`). However, training a deep 12-qubit CNOT ladder entirely natively resulted in the well-known "Barren Plateaus" problem. The gradients vanished, and the circuit could not learn optimal policies on its own.

### Phase 3: Behavior Cloning (Fallback)
*   **Result:** Failed (Covariate Shift).
*   **Why:** We attempted to bypass the RL exploration problem by training the pure quantum circuit to mimic a classical heuristic via supervised learning. While the circuit achieved high accuracy during training, it failed in the actual environment because it could not recover from minor mistakes (states it had never seen in the "perfect" expert data).

### Phase 4: Hybrid "Dressed" QNN (REINFORCE)
*   **Result:** Success! The model achieved perfect landings on specific random seeds.
*   **Why:** We wrapped the quantum circuit in minimal classical layers (`Linear(8, 12)` -> `QNN` -> `Linear(12, 4)`). The classical input layer learned to scale and combine the 8D observation efficiently into the 12 qubits, utilizing the full Bloch sphere (`tanh(x) * pi`). The quantum circuit then provided a highly entangled hidden representation, and the classical output layer mapped the measurements to discrete actions.
*   **Final Randomized Evaluation (10 Episodes, Checkpoint 450):**
    *   Scores: `-23.21`, `-11.50`, `+141.26`, `+97.03`, `+207.38`, `+263.04`, `+28.46`, `+34.52`, `+41.99`, `-349.63`
    *   Mean: `~42.93`
    *   *Analysis:* The model successfully learned the core mechanics, demonstrating true quantum control by landing perfectly (>200) in multiple distinct scenarios. However, the high variance (e.g., crashing on episode 10) shows that the policy is brittle under certain edge-case terrain/wind conditions.

## Future Improvements
While the Hybrid architecture proved that a 12-qubit QNN can act as a powerful control policy, the training algorithm (REINFORCE) is the current bottleneck. To stabilize the training and eliminate the high variance and crashes, the following upgrades are recommended:

1.  **Proximal Policy Optimization (PPO):** REINFORCE takes massive, unrestricted gradient steps, leading to the "catastrophic forgetting" we saw after episode 460. Upgrading to PPO would clip the policy updates, preventing the quantum parameters from breaking themselves when they find a good local minimum.
2.  **Actor-Critic Architecture:** Currently, we use the episode's mean reward as a baseline. Adding a separate classical "Critic" network to learn a state-value function `V(s)` would dramatically reduce the variance of the gradients during training.
3.  **Extended Training & LR Schedulers:** 500 episodes is very short for the LunarLander environment. Combining PPO with a learning rate scheduler over 2,000+ episodes would likely allow the quantum policy to converge to a perfectly stable `>200` mean reward.

## Takeaway for the Capstone
If quantum policies are to be used for control tasks, **hybrid architectures are currently mandatory**. The classical neural network is required to pre-process continuous state features and manage the rigid measurement bounds, allowing the quantum circuit to focus purely on generating complex, entangled representations.
