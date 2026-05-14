import argparse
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cpu") # CPU is fine for fast deterministic eval
    env = gym.make("LunarLander-v3")

    v1_path = "side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce/policy_450.pth" # Usually policy_450.pth was the best saved checkpoint in earlier steps, or final if available. Let's try 450 first, fallback to final.
    import os
    if not os.path.exists(v1_path):
        v1_path = "side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce/policy_final.pth"

    v2_path = "side_tasks/lunar_lander_12q_rl/runs/hybrid_reinforce_v2/policy_final.pth"

    print("Loading V1 (Original) Policy...")
    policy_v1 = PolicyV1().to(device)
    try:
        policy_v1.load_state_dict(torch.load(v1_path, map_location=device, weights_only=True), strict=False)
        print("V1 loaded successfully.")
    except Exception as e:
        print(f"Error loading V1: {e}")
        return

    print("Loading V2 (QAS Optimized) Policy...")
    policy_v2 = PolicyV2().to(device)
    try:
        policy_v2.load_state_dict(torch.load(v2_path, map_location=device, weights_only=True), strict=False)
        print("V2 loaded successfully.")
    except Exception as e:
        print(f"Error loading V2: {e}")
        return

    print(f"\nEvaluating both models for {args.episodes} episodes on identical seeds...")
    
    v1_rewards = evaluate_model(policy_v1, env, device, episodes=args.episodes)
    v2_rewards = evaluate_model(policy_v2, env, device, episodes=args.episodes)

    print("\n--- Results ---")
    print(f"{'Metric':<10} | {'V1 (Dense)':<15} | {'V2 (Sparse QAS)':<15}")
    print("-" * 45)
    print(f"{'Mean':<10} | {np.mean(v1_rewards):>15.2f} | {np.mean(v2_rewards):>15.2f}")
    print(f"{'Std Dev':<10} | {np.std(v1_rewards):>15.2f} | {np.std(v2_rewards):>15.2f}")
    print(f"{'Max':<10} | {np.max(v1_rewards):>15.2f} | {np.max(v2_rewards):>15.2f}")
    print(f"{'Min':<10} | {np.min(v1_rewards):>15.2f} | {np.min(v2_rewards):>15.2f}")

if __name__ == "__main__":
    main()
