"""QAS for Hybrid Quantum RL — builds circuit architecture with a DQN meta-agent,
uses NoiseRL structural cleanup as a regularizer, and finetunes with REINFORCE.

Adapted from: CRLQAS (compact encoding), QASER (multi-objective reward),
NoiseRL (action masking pattern from noiserl/qas.py).

Circuit-level utilities live in noiserl.qas and are imported here.
"""

import argparse
import time
import random
from collections import deque

import gymnasium as gym
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

from noiserl.qas import (
    GateSpec,
    FEATURE_DIM,
    build_gate_action_space,
    encode_circuit_features,
    build_action_mask,
    gate_list_to_qiskit,
    qiskit_to_gate_list,
    structural_simplify,
)

N_QUBITS = 12
MAX_GATES = 20


def configure_torch_device(use_cuda=False):
    if not use_cuda:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        print("Warning: --cuda was passed, but no CUDA device found. Using CPU.")
        return torch.device("cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


def build_action_space(n_qubits: int) -> list[GateSpec]:
    actions = []
    for q in range(n_qubits):
        for gate in ('RX', 'RY', 'RZ'):
            actions.append(GateSpec(gate_type=gate, qubits=[q]))
    for c in range(n_qubits):
        for t in range(n_qubits):
            if c != t:
                actions.append(GateSpec(gate_type='CNOT', qubits=[c, t]))
    return actions


ACTION_SPACE = build_gate_action_space(N_QUBITS)


# ---------------------------------------------------------------------------
# Dynamic quantum policy with mutable gate list
# ---------------------------------------------------------------------------

class DynamicQuantumPolicy(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, obs_dim=8, n_actions=4):
        super().__init__()
        self.n_qubits = n_qubits
        self.fc_in = nn.Linear(obs_dim, n_qubits)
        self.fc_out = nn.Linear(n_qubits, n_actions)
        self.gate_list: list[GateSpec] = []
        if torch.cuda.is_available():
            self.dev = qml.device("lightning.gpu", wires=n_qubits)
        else:
            self.dev = qml.device("default.qubit", wires=n_qubits)
        self.qlayer = None
        self._build_qlayer()

    def _build_qlayer(self):
        gate_list = self.gate_list.copy()
        diff_method = "adjoint" if "lightning.gpu" in self.dev.name else "backprop"
        # Hoist before @qml.qnode — some PennyLane versions resolve decorator-local
        # names at decoration time, making post-decorator assignments unreachable.
        n_params = sum(1 for g in gate_list if g.gate_type in ('RX', 'RY', 'RZ'))
        weight_shapes = {"weights": (max(n_params, 1),)}

        @qml.qnode(self.dev, interface="torch", diff_method=diff_method)
        def _qnode(inputs, weights):
            for q in range(self.n_qubits):
                val = inputs[q] if len(inputs.shape) == 1 else inputs[:, q]
                qml.RX(val, wires=q)

            param_idx = 0
            for spec in gate_list:
                if spec.gate_type in ('RX', 'RY', 'RZ'):
                    gate_fn = getattr(qml, spec.gate_type)
                    gate_fn(weights[param_idx], wires=spec.qubits[0])
                    param_idx += 1
                elif spec.gate_type == 'CNOT':
                    qml.CNOT(wires=spec.qubits)

            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        self.qlayer = qml.qnn.TorchLayer(_qnode, weight_shapes)

    def get_variational_weights(self):
        """Extract the current learned rotation angles as a flat tensor."""
        return list(self.qlayer.qnode_weights.values())[0].detach()

    def forward(self, obs):
        x = self.fc_in(obs)
        x = torch.tanh(x) * torch.pi
        x = self.qlayer(x)
        x = x.to(self.fc_out.weight.device)
        x = self.fc_out(x)
        return torch.softmax(x, dim=-1)


# ---------------------------------------------------------------------------
# Meta-agent (DQN) with mask support
# ---------------------------------------------------------------------------

class MetaAgent(nn.Module):
    def __init__(self, state_dim, n_actions):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, n_actions)
        self.optimizer = optim.Adam(self.parameters(), lr=1e-3)
        self.memory = deque(maxlen=2000)
        self.batch_size = 32
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    # Fix #4 continued: mask-aware action selection
    def select_action(self, state, mask=None):
        if random.random() < self.epsilon:
            valid = np.where(mask)[0] if mask is not None else np.arange(len(ACTION_SPACE))
            return np.random.choice(valid)
        with torch.no_grad():
            device = next(self.parameters()).device
            q_values = self(torch.FloatTensor(state).unsqueeze(0).to(device)).squeeze(0)
            if mask is not None:
                q_values[~torch.tensor(mask, dtype=torch.bool, device=device)] = -1e9
            return q_values.argmax().item()

    def store(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        device = next(self.parameters()).device
        states = torch.FloatTensor(np.array(states)).to(device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
        next_states = torch.FloatTensor(np.array(next_states)).to(device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

        q_values = self(states).gather(1, actions)
        with torch.no_grad():
            max_next = self(next_states).max(1)[0].unsqueeze(1)
            targets = rewards + (1 - dones) * self.gamma * max_next

        loss = F.mse_loss(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


def optimize_circuit_structure(policy):
    """Structurally simplify the policy's gate_list via noiserl.qas.structural_simplify.

    Handles the PennyLane-specific detail of extracting real learned weights and
    padding for newly appended rotation gates that have no trained value yet.
    """
    if len(policy.gate_list) == 0:
        return policy.gate_list
    # Pad weights for any rotation gate added since the last _build_qlayer() call.
    current_weights = policy.get_variational_weights()
    n_rot = sum(1 for g in policy.gate_list if g.gate_type in ('RX', 'RY', 'RZ'))
    if len(current_weights) < n_rot:
        pad = torch.zeros(n_rot - len(current_weights))
        weights = torch.cat([current_weights, pad])
    else:
        weights = current_weights
    qc = gate_list_to_qiskit(policy.gate_list, weights, n_qubits=N_QUBITS)
    qc = structural_simplify(qc)
    return qiskit_to_gate_list(qc)


# ---------------------------------------------------------------------------
# Fix #5: QASER-style multi-objective reward
# ---------------------------------------------------------------------------

def compute_reward(curr_perf, prev_perf, gate_count, prev_gate_count, threshold):
    """Multi-objective reward balancing accuracy vs. circuit depth.

    From QASER: simultaneously optimize contradictory objectives instead of
    a single scalar with arbitrary ±5 bonuses.
    """
    perf_improvement = (curr_perf - prev_perf) / (abs(threshold) + 1e-8)
    depth_cost = -0.05 * gate_count / MAX_GATES
    efficiency_bonus = 0.1 * (prev_gate_count - gate_count) / MAX_GATES

    reward = perf_improvement + depth_cost + efficiency_bonus

    if curr_perf >= threshold:
        reward += 5.0

    return np.clip(reward, -2.0, 6.0)


# ---------------------------------------------------------------------------
# Inner loop: REINFORCE finetuning
# ---------------------------------------------------------------------------

def finetune_policy_params(policy, env, device, n_steps=100):
    optimizer = optim.Adam(policy.parameters(), lr=0.05)
    for _ in range(n_steps):
        state, _ = env.reset()
        log_probs, rewards = [], []
        done = False
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            probs = policy(state_tensor).squeeze(0)
            m = Categorical(probs)
            action = m.sample()
            log_probs.append(m.log_prob(action))
            state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            rewards.append(reward)

        returns = []
        R = 0
        for r in rewards[::-1]:
            R = r + 0.99 * R
            returns.insert(0, R)
        returns = torch.tensor(returns).to(device)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        else:
            returns = returns - returns.mean()

        loss = torch.stack([-lp * R for lp, R in zip(log_probs, returns)]).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def evaluate_policy(policy, env, device, n_episodes=5):
    total = 0.0
    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        while not done:
            with torch.no_grad():
                t = torch.FloatTensor(state).unsqueeze(0).to(device)
                action = policy(t).squeeze(0).argmax().item()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
    return total / n_episodes


# ---------------------------------------------------------------------------
# Outer loop: architecture search episode
# ---------------------------------------------------------------------------

def architecture_search_episode(arch_agent, env, device, max_gates=MAX_GATES, threshold=-100.0):
    policy = DynamicQuantumPolicy(n_qubits=N_QUBITS).to(device)
    prev_perf = evaluate_policy(policy, env, device, n_episodes=3)
    prev_gate_count = len(policy.gate_list)

    state = encode_circuit_features(policy.gate_list)

    curr_perf = prev_perf
    for step in range(max_gates):
        mask = build_action_mask(policy.gate_list, ACTION_SPACE, max_gates=MAX_GATES)
        if not mask.any():
            break

        action_idx = arch_agent.select_action(state, mask)
        gate_spec = ACTION_SPACE[action_idx]

        policy.gate_list.append(gate_spec)

        optimized = optimize_circuit_structure(policy)
        policy.gate_list = optimized
        policy._build_qlayer()

        finetune_policy_params(policy, env, device, n_steps=20)
        curr_perf = evaluate_policy(policy, env, device, n_episodes=3)

        next_state = encode_circuit_features(policy.gate_list)
        gate_count = len(policy.gate_list)

        if curr_perf >= threshold:
            r = compute_reward(curr_perf, prev_perf, gate_count, prev_gate_count, threshold)
            arch_agent.store(state, action_idx, r, next_state, True)
            arch_agent.train_step()
            break
        elif step == max_gates - 1:
            r = compute_reward(curr_perf, prev_perf, gate_count, prev_gate_count, threshold)
            r -= 2.0  # terminal failure penalty
            arch_agent.store(state, action_idx, r, next_state, True)
        else:
            r = compute_reward(curr_perf, prev_perf, gate_count, prev_gate_count, threshold)
            arch_agent.store(state, action_idx, r, next_state, False)

        arch_agent.train_step()
        prev_perf = curr_perf
        prev_gate_count = gate_count
        state = next_state

    return policy, curr_perf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="LunarLander-v3")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()

    device = configure_torch_device(args.cuda)
    env = gym.make(args.env_id)
    arch_agent = MetaAgent(FEATURE_DIM, len(ACTION_SPACE)).to(device)

    print(f"QAS | {args.episodes} episodes | state_dim={FEATURE_DIM} | actions={len(ACTION_SPACE)} | {device}")
    best_perf = -float('inf')
    best_gates = []
    threshold = -150.0

    for episode in range(1, args.episodes + 1):
        t0 = time.perf_counter()
        policy, perf = architecture_search_episode(
            arch_agent, env, device, max_gates=10, threshold=threshold,
        )
        elapsed = time.perf_counter() - t0

        print(
            f"Episode {episode:03d} | Perf: {perf:7.2f} | Thresh: {threshold:7.2f} "
            f"| Gates: {len(policy.gate_list)} | ε: {arch_agent.epsilon:.3f} | {elapsed:.1f}s"
        )

        if perf > best_perf:
            best_perf = perf
            best_gates = policy.gate_list.copy()
            threshold = max(threshold, perf - 50.0)

    print(f"\nBest architecture (reward: {best_perf:.2f}):")
    for g in best_gates:
        print(f"  {g}")


if __name__ == "__main__":
    main()
