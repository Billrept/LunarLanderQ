# Hybrid Classical-Quantum Architecture (V1 Dense Ansatz)

This is historical documentation for the v1 hand-designed dense ansatz baseline.
The current project direction is the QAS-derived v2 policy documented in
`QAS_ANALYSIS.md` and summarized in `README.md`.

This document provides an in-depth breakdown of the Hybrid Quantum Neural Network used to successfully solve the LunarLander environment, along with instructions on how to run the training and evaluation scripts.

## 1. Why Hybrid?
Pure Variational Quantum Circuits (VQCs) struggle with complex, high-variance reinforcement learning environments due to limited qubit capacity, rigid measurement bounds (e.g., PauliZ must be between `[-1, 1]`), and vanishing gradients (Barren Plateaus). 

To solve this, we use a **Hybrid Architecture**—specifically a "Dressed" QNN. In this model, the quantum circuit acts as the central hidden layer, "dressed" by classical PyTorch neural network layers on both the input and output sides.

## 2. The Architecture in Depth

Our PyTorch `QuantumPolicy` module is structured as a sequential three-layer "sandwich":

### Layer 1: Classical Input Layer (Feature Extractor)
*   **Type:** PyTorch `nn.Linear(8, 12)`
*   **Role:** LunarLander provides an 8-dimensional continuous observation vector (x, y, velocities, angle, etc.). We need to map this to our 12 qubits. Rather than hard-coding a mapping, this linear layer *learns* the optimal linear combinations of the 8 features to generate 12 parameters.
*   **Activation:** `torch.tanh(x) * torch.pi`
    *   The `tanh` squashes the unbounded classical values into a strict `[-1, 1]` range.
    *   Multiplying by `pi` scales this range to `[-π, π]`. This is critical: it allows the downstream quantum rotational gates to utilize the *entire* Bloch sphere. Without it, the circuit would only explore a tiny ~18% sliver of the possible rotational states.

### Layer 2: Quantum Hidden Layer (The VQC)
*   **Type:** PennyLane `qml.qnn.TorchLayer` (12 qubits)
*   **Role:** This layer takes the 12 classical parameters and maps them into a highly entangled quantum state.
*   **Encoding:** 12 `RX` gates encode the scaled classical features into the quantum state.
*   **Variational ansatz:** 2 layers of parameterized `Rot` (phi, theta, omega) gates applied to all 12 qubits, interleaved with a cascading ladder of `CNOT` gates. This generates deep entanglement, allowing the circuit to act as a highly expressive, non-linear function approximator.
*   **Measurement:** We measure the `qml.expval(qml.PauliZ)` of *all 12 qubits*. Measuring all qubits extracts maximum information from the quantum state to pass to the final layer.

### Layer 3: Classical Output Layer (Policy Head)
*   **Type:** PyTorch `nn.Linear(12, 4)`
*   **Role:** The quantum layer outputs 12 expectation values strictly bound between `[-1, 1]`. This classical layer takes those 12 values and learns how to map them to the 4 possible discrete actions the lunar lander can take (Do nothing, Fire left, Fire main, Fire right).
*   **Activation:** `torch.softmax(x, dim=-1)`
    *   This converts the raw outputs into a strict probability distribution where all 4 action probabilities sum to 1.0. This allows the REINFORCE algorithm to sample actions probabilistically.
*   **Temperature:** A trainable inverse-temperature scalar multiplies the logits before softmax. This gives the policy a controlled way to adjust exploration confidence instead of becoming overconfident only through large output-layer weights.

## 3. How Gradients Flow (Backprop vs. Parameter-Shift)

Because the entire model is wrapped as a PyTorch `nn.Module`, the optimizer (`Adam`) sees the quantum circuit as just another layer. 
*   **During Simulation:** We use `diff_method="backprop"`. This leverages PennyLane's ability to compute exact analytic gradients of the quantum simulator state vector in a single pass.
*   **GPU Acceleration:** We've upgraded the simulator backend to `lightning.gpu` (via the `pennylane-lightning-gpu` plugin) when CUDA is available. This allows the state vector math to execute natively on the GPU, avoiding the CPU/GPU transfer bottleneck. If CUDA is not available, it safely falls back to `default.qubit`.
*   **If Deployed to Real Hardware:** We would switch to the `parameter-shift` rule, where PennyLane automatically queries the quantum hardware multiple times with slightly shifted parameters to calculate the gradients mechanically.

Training now follows the TensorFlow Quantum tutorial pattern more closely:
* The input layer, quantum layer, and output policy head use separate Adam optimizers.
* REINFORCE updates are computed from small batches of episodes, reducing single-episode variance.
* Checkpoints are selected by evaluating every saved checkpoint on the same deterministic seed set.

---

## How to Run & Test

### 1. Training the Hybrid Model
To start a fresh training run using the REINFORCE (Policy Gradient) algorithm:

```bash
chmod +x side_tasks/lunar_lander_12q_rl/run_hybrid_reinforce.sh
./side_tasks/lunar_lander_12q_rl/run_hybrid_reinforce.sh
```

Training runs on CPU by default. If your PyTorch install can access CUDA, add `--cuda` to move PyTorch tensors and model parameters onto the GPU and enable throughput-oriented CUDA settings.

**What it does:**
* Runs 500 episodes.
* Prints the rolling average reward every episode and a batch update summary after each optimizer step.
* Automatically saves a PyTorch checkpoint (`.pth`) every 50 episodes to `side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce/`.

### 2. Focused Peak Search
The saved checkpoints show that `policy_450.pth` is the best stable checkpoint, while the training log's strongest rolling window is usually later, around episodes `470-482`. To avoid rerunning the first 450 episodes, run:

```bash
./side_tasks/lunar_lander_12q_rl/run_peak_search.sh --cuda
```

This resumes from `runs/hybrid_reinforce/policy_450.pth`, trains global episodes `451-500`, and saves every 5 episodes under `runs/hybrid_peak_search/`. Because the original checkpoints store model weights only, this resumes the policy but not the original Adam optimizer momentum.

The training log includes diagnostic fields:
* `GradNorm`: size of the policy update signal before gradient clipping.
* `Entropy`: how exploratory the action distribution is.
* `MaxProb`: how deterministic the policy is becoming.
* `Steps`: episode length.
* `Actions`: action counts for `[nothing,left,main,right]`.

### 3. Evaluating a Trained Checkpoint
Once you have trained the model (or if you want to test an existing checkpoint), use the evaluation script. This script loads the saved weights, turns off exploration (uses deterministic `argmax` actions), and plays the environment to see how well it lands.

```bash
.quan/bin/python side_tasks/lunar_lander_12q_rl/evaluate_pennylane.py \
  --model-path side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce/policy_450.pth \
  --episodes 5 \
  --cuda \
  --render
```

**Arguments:**
* `--model-path`: Path to the `.pth` weights you want to test.
* `--episodes`: Number of deterministic rollouts to perform.
* `--cuda`: Use CUDA for PyTorch tensors and model parameters. Exits if CUDA is unavailable.
* `--render`: Include this flag to visually render the environment live on your screen.

### 4. Comparing V1 and V2 Checkpoints
To scan saved v1/v2 checkpoints and compare the best model from each run:

```bash
.quan/bin/python side_tasks/lunar_lander_12q_rl/compare_v1_v2_best.py \
  --episodes 10
```

This uses the same deterministic seed set for both policies.
