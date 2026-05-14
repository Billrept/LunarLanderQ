import argparse
import os
import glob
import gymnasium as gym
import torch
import numpy as np

# Import the original V1 policy
from pennylane_reinforce import QuantumPolicy as PolicyV1
# Import the QAS optimized V2 policy
from v2_pennylane_reinforce import QuantumPolicy as PolicyV2

def evaluate_model(policy, env, device, episodes=10, start_seed=42):
    rewards = []
    for episode in range(episodes):
        state, _ = env.reset(seed=start_seed + episode)
        done = False
        total_reward = 0.0
        while not done:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                probs = policy(state_tensor).squeeze(0)
            action = probs.argmax().item()
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        rewards.append(total_reward)
    return rewards

def find_best_checkpoint(policy_class, run_dir, env, device):
    checkpoints = glob.glob(os.path.join(run_dir, "*.pth"))
    if not checkpoints:
        return None, None
    
    best_path = None
    best_reward = -float('inf')
    
    print(f"Scanning {len(checkpoints)} checkpoints in {run_dir}...")
    for ckpt in sorted(checkpoints):
        policy = policy_class().to(device)
        try:
            policy.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=False)
        except Exception as e:
            continue
            
        # Fast evaluation to rank checkpoints
        rewards = evaluate_model(policy, env, device, episodes=3, start_seed=100)
        mean_reward = np.mean(rewards)
        
        if mean_reward > best_reward:
            best_reward = mean_reward
            best_path = ckpt
            
    return best_path, best_reward

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    device = torch.device("cpu") # CPU is fine for fast deterministic eval
    env = gym.make("LunarLander-v3")

    v1_dir = "side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce"
    v2_dir = "side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce_v2"

    print("--- Finding Best V1 Policy ---")
    best_v1_path, _ = find_best_checkpoint(PolicyV1, v1_dir, env, device)
    print(f"Best V1 Checkpoint: {best_v1_path}")

    print("\n--- Finding Best V2 Policy ---")
    best_v2_path, _ = find_best_checkpoint(PolicyV2, v2_dir, env, device)
    print(f"Best V2 Checkpoint: {best_v2_path}")

    if not best_v1_path or not best_v2_path:
        print("Missing checkpoints. Cannot compare.")
        return

    # Load the best models
    policy_v1 = PolicyV1().to(device)
    policy_v1.load_state_dict(torch.load(best_v1_path, map_location=device, weights_only=True), strict=False)
    
    policy_v2 = PolicyV2().to(device)
    policy_v2.load_state_dict(torch.load(best_v2_path, map_location=device, weights_only=True), strict=False)

    print(f"\nEvaluating BEST models for {args.episodes} episodes on identical seeds (seed=42)...")
    
    v1_rewards = evaluate_model(policy_v1, env, device, episodes=args.episodes, start_seed=42)
    v2_rewards = evaluate_model(policy_v2, env, device, episodes=args.episodes, start_seed=42)

    print("\n--- Final Results ---")
    print(f"{'Metric':<10} | {'V1 (Best)':<15} | {'V2 (Best QAS)':<15}")
    print("-" * 45)
    print(f"{'Mean':<10} | {np.mean(v1_rewards):>15.2f} | {np.mean(v2_rewards):>15.2f}")
    print(f"{'Std Dev':<10} | {np.std(v1_rewards):>15.2f} | {np.std(v2_rewards):>15.2f}")
    print(f"{'Max':<10} | {np.max(v1_rewards):>15.2f} | {np.max(v2_rewards):>15.2f}")
    print(f"{'Min':<10} | {np.min(v1_rewards):>15.2f} | {np.min(v2_rewards):>15.2f}")

if __name__ == "__main__":
    main()
