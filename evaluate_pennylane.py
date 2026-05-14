import argparse
import os
import gymnasium as gym
import numpy as np
import torch
import pennylane as qml
from pennylane_reinforce import configure_torch_device

def evaluate_policy(args):
    device = configure_torch_device(args.cuda)
    
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found at {args.model_path}")

    if "v2" in args.model_path:
        from v2_pennylane_reinforce import QuantumPolicy
    else:
        from pennylane_reinforce import QuantumPolicy

    policy = QuantumPolicy(n_qubits=args.qubits, n_layers=args.depth).to(device)
        
    state_dict = torch.load(args.model_path, map_location=device, weights_only=True)
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint keys: {unexpected}")
    if missing and missing != ["log_beta"]:
        raise RuntimeError(f"Missing checkpoint keys: {missing}")
    policy.eval()
    
    # Use "human" render mode for live visualization on the screen
    env = gym.make(args.env_id, render_mode="human" if args.render else None)
    
    rewards = []
    
    print(f"Evaluating model: {args.model_path} for {args.episodes} episodes on {device}...")
    if device.type == "cuda":
        print(f"CUDA device: {torch.cuda.get_device_name(device)}")
    
    for ep in range(args.episodes):
        # Use a random seed if args.seed is None, otherwise use the fixed seed sequence
        current_seed = args.seed + ep if args.seed is not None else np.random.randint(0, 100000)
        obs, _ = env.reset(seed=current_seed)
        total_reward = 0
        done = False
        
        while not done:
            with torch.no_grad():
                state_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                probs = policy(state_tensor).squeeze(0)
                # For deterministic evaluation, take the argmax
                action = probs.argmax().item()
                
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated
            
        rewards.append(total_reward)
        print(f"Episode {ep + 1:02d} Reward: {total_reward:8.2f}")
        
    env.close()
    
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    print(f"---")
    print(f"Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", default="LunarLander-v3")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--qubits", type=int, default=12)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None, help="Fixed seed. If not provided, random seeds are used.")
    parser.add_argument("--render", action="store_true", help="Live visualize the environment in a window")
    parser.add_argument("--cuda", action="store_true", help="Use CUDA for PyTorch tensors/model parameters with throughput-oriented settings")
    args = parser.parse_args()
    
    evaluate_policy(args)
