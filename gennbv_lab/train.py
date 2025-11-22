import argparse
import sys
import isaacsim # Required to set up paths
from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Train GenNBV with Isaac Lab.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments.")
parser.add_argument("--seed", type=int, default=42, help="Random seed.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Import extensions after launching app
import torch
from isaaclab.envs import ManagerBasedRLEnv
from gennbv_lab.env.gennbv_config import GenNBVEnvCfg

def main():
    """Train the agent."""
    # Create environment configuration
    env_cfg = GenNBVEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    # Create environment
    env = ManagerBasedRLEnv(cfg=env_cfg, device=args_cli.device)
    
    # Reset environment
    obs, _ = env.reset()
    
    # Training loop (placeholder)
    print("Starting training loop...")
    for i in range(100):
        # Sample random actions
        actions = torch.rand((env.num_envs, 4), device=env.device) * 2 - 1
        
        # Step environment
        obs, rew, terminated, truncated, info = env.step(actions)
        
        if i % 10 == 0:
            print(f"Step {i}: Reward mean = {rew.mean().item()}")
            
    # Close environment
    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
