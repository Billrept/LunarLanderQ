import argparse
import os
import time
import gymnasium as gym
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


def configure_torch_device(use_cuda=False):
    if not use_cuda:
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("--cuda was passed, but PyTorch cannot access a CUDA device.")

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda")


def load_policy_state(policy, model_path, device):
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys in {model_path}: {unexpected}")
    if missing and missing != ["log_beta"]:
        raise RuntimeError(f"Missing checkpoint keys in {model_path}: {missing}")


class QuantumPolicy(nn.Module):
    def __init__(self, n_qubits=12, n_layers=2, obs_dim=8, n_actions=4):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.dev = qml.device("default.qubit", wires=n_qubits)

        # 1. Classical Input Layer
        self.fc_in = nn.Linear(obs_dim, n_qubits)

        # 2. Quantum Hidden Layer
        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def _qnode(inputs, weights):
            # Encoding (same as before)
            for q in range(self.n_qubits):
                if len(inputs.shape) == 1:
                    val = inputs[q]
                else:
                    val = inputs[:, q]
                qml.RX(val, wires=q)
                
            # Architecture discovered by QAS meta-agent
            # CNOT(3, 11), CNOT(4, 10), CNOT(11, 7)
            qml.CNOT(wires=[3, 11])
            qml.CNOT(wires=[4, 10])
            qml.CNOT(wires=[11, 7])
                
            # Output: PauliZ expectation values for all 12 qubits
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        # Since this specific architecture discovered 0 parameterized rotation gates, 
        # the weights tensor is empty. We give it a dummy shape so PyTorch doesn't complain.
        weight_shapes = {"weights": (1,)}
        self.qlayer = qml.qnn.TorchLayer(_qnode, weight_shapes)
        
        # 3. Classical Output Layer
        self.fc_out = nn.Linear(n_qubits, n_actions)

    def forward(self, x):
        # Forward pass through the sandwich
        x = self.fc_in(x)
        x = torch.tanh(x) * torch.pi # Squash to [-1, 1] and scale to [-pi, pi]
        x = self.qlayer(x)
        x = self.fc_out(x)
        return torch.softmax(x, dim=-1)

def train_reinforce(args):
    env = gym.make(args.env_id)
    device = configure_torch_device(args.cuda)
    policy = QuantumPolicy(n_qubits=args.qubits, n_layers=args.depth, n_actions=args.actions).to(device)
    if args.resume_from:
        load_policy_state(policy, args.resume_from, device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr)
    
    os.makedirs(args.out_dir, exist_ok=True)
    rewards_history = []
    
    t0 = time.perf_counter()
    end_episode = args.start_episode + args.episodes
    print(f"Starting REINFORCE training in {args.out_dir} on {device}")
    if args.resume_from:
        print(f"Resumed policy weights from {args.resume_from}")
    print(f"Episode range: {args.start_episode + 1}-{end_episode}")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(device)}")
    
    for episode in range(args.start_episode + 1, end_episode + 1):
        state, _ = env.reset(seed=args.seed + episode)
        log_probs = []
        rewards = []
        entropies = []
        max_probs = []
        action_counts = np.zeros(args.actions, dtype=np.int64)
        done = False
        
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            probs = policy(state_tensor).squeeze(0)
            m = Categorical(probs)
            action = m.sample()
            
            log_probs.append(m.log_prob(action))
            entropies.append(m.entropy())
            max_probs.append(probs.max())
            action_counts[action.item()] += 1
            state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            rewards.append(reward)
            
        returns = []
        R = 0
        for r in rewards[::-1]:
            R = r + args.gamma * R
            returns.insert(0, R)
            
        returns = torch.tensor(returns, dtype=torch.float32, device=device)
        if len(returns) > 1:
            # The mean acts as the baseline here to reduce variance
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        else:
            returns = returns - returns.mean() # For 1-step episodes
            
        policy_loss = []
        for log_prob, R in zip(log_probs, returns):
            policy_loss.append(-log_prob * R)
            
        optimizer.zero_grad()
        loss = torch.stack(policy_loss).sum()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
        optimizer.step()
        
        total_reward = sum(rewards)
        rewards_history.append(total_reward)
        avg_10 = np.mean(rewards_history[-10:]) if len(rewards_history) >= 10 else np.mean(rewards_history)
        elapsed = time.perf_counter() - t0
        mean_entropy = torch.stack(entropies).mean().item()
        mean_max_prob = torch.stack(max_probs).mean().item()
        action_mix = ",".join(str(int(count)) for count in action_counts)
        
        print(
            f"Episode {episode:04d} | Reward: {total_reward:8.2f} | Avg 10: {avg_10:8.2f} "
            f"| Loss: {loss.item():8.2f} | GradNorm: {grad_norm.item():8.2f} "
            f"| Entropy: {mean_entropy:5.3f} | MaxProb: {mean_max_prob:5.3f} "
            f"| Steps: {len(rewards):4d} | Actions: [{action_mix}] | Elapsed: {elapsed:.1f}s",
            flush=True,
        )
        
        if args.checkpoint_every > 0 and episode % args.checkpoint_every == 0:
            torch.save(policy.state_dict(), f"{args.out_dir}/policy_{episode}.pth")

    torch.save(policy.state_dict(), f"{args.out_dir}/policy_final.pth")
    env.close()
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="LunarLander-v3")
    parser.add_argument("--qubits", type=int, default=12)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--actions", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--start-episode", type=int, default=0, help="Global episode offset for resume runs and seed continuity")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Save policy_N.pth every N global episodes; use 0 to disable periodic saves")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out-dir", default="side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce_v2")
    parser.add_argument("--resume-from", default=None, help="Checkpoint path to continue training from")
    parser.add_argument("--cuda", action="store_true", help="Use CUDA for PyTorch tensors/model parameters with throughput-oriented settings")
    args = parser.parse_args()
    train_reinforce(args)
