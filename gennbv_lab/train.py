import argparse
import sys
import time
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
from gennbv_lab.env.gennbv_env import GenNBVEnv  # Use custom environment class

def main():
    """Main training loop."""
    # Create environment configuration
    env_cfg = GenNBVEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    # Create environment - use custom GenNBVEnv class
    print(f"[INFO] Creating environment with {env_cfg.scene.num_envs} envs...", flush=True)
    env = GenNBVEnv(cfg=env_cfg, render_mode=None)
    
    # Reset environment
    obs, _ = env.reset()
    print(f"[INFO] Environment created. Observation keys: {obs.keys()}", flush=True)
    print(f"[INFO] Observation shapes:", flush=True)
    for key, value in obs.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                print(f"  {key}.{sub_key}: {sub_value.shape}", flush=True)
        else:
            print(f"  {key}: {value.shape}", flush=True)
    
    print(f"[INFO]: Completed setting up the environment...", flush=True)
    
    # Print debug info for first few environments to verify dynamic loading
    print("-" * 50, flush=True)
    print("[INFO] Environment Setup Verification:", flush=True)
    if hasattr(env, 'scene_names') and hasattr(env, 'scene_ids'):
        for i in range(min(5, env.num_envs)):
            sid = env.scene_ids[i].item()
            sname = env.scene_names[sid]
            voxels = env.num_valid_voxel_gt[i].item()
            print(f"  Env {i}: Scene ID={sid}, Name={sname}, Valid Voxels={voxels:.1f}", flush=True)
    print("-" * 50, flush=True)
    
    # Training loop
    print("Starting training loop...", flush=True)
    
    # Track metrics
    step_start_time = time.time()
    episode_rewards = []
    episode_lengths = []
    
    # Create checkpoints directory
    import os
    import csv
    checkpoints_dir = "checkpoints"
    os.makedirs(checkpoints_dir, exist_ok=True)
    
    # Initialize detailed logger
    log_file = open('detailed_log.csv', 'w', newline='')
    writer = csv.writer(log_file)
    writer.writerow(['step', 'env_id', 'scene_id', 'scene_name', 'valid_voxels', 'current_coverage', 'reward'])
    
    for i in range(100):
        # Sample random 5D actions: [vx, vy, vz, yaw_rate, pitch_rate]
        actions = torch.rand((env.num_envs, 5), device=env.device) * 2 - 1  # Range: [-1, 1]
        
        # Step environment
        obs, rew, terminated, truncated, info = env.step(actions)
        
        # Log detailed metrics
        if "log" in info:
            log_data = info["log"]
            scene_ids = log_data["scene_id"]
            valid_voxels = log_data["valid_voxels"]
            current_coverage = log_data["current_coverage"]
            
            # Write row for each environment
            for env_id in range(env.num_envs):
                sid = scene_ids[env_id].item()
                sname = env.scene_names[sid] if hasattr(env, 'scene_names') else f"scene_{sid}"
                
                writer.writerow([
                    i, 
                    env_id, 
                    sid, 
                    sname, 
                    f"{valid_voxels[env_id].item():.1f}", 
                    f"{current_coverage[env_id].item():.4f}",
                    f"{rew[env_id].item():.4f}"
                ])
            
            # Flush periodically
            if i % 10 == 0:
                log_file.flush()
        
        if i % 10 == 0:
            current_time = time.time()
            step_time = current_time - step_start_time
            fps = (10 * env.num_envs) / step_time if step_time > 0 else 0
            print(f"Step {i}: Reward mean = {rew.mean():.4f}, FPS = {fps:.1f}", flush=True)
            step_start_time = current_time
            
        # Save checkpoint periodically
        if i % 50 == 0:
            checkpoint_path = f"{checkpoints_dir}/model_{i}.pt"
            torch.save({
                'step': i,
                'env_state': obs,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}", flush=True)
    
    print(f"Training complete. Total time: {time.time() - step_start_time:.2f}s", flush=True)
    log_file.close()
    print("Detailed logs saved to detailed_log.csv", flush=True)
    
    # Save final checkpoint
    torch.save({
        'step': 100,
        'env_state': obs,
    }, f"{checkpoints_dir}/model_final.pt")
    print(f"Saved final checkpoint to {checkpoints_dir}/model_final.pt", flush=True)
    
    # Cleanup
    env.close()
    
if __name__ == "__main__":
    main()
    simulation_app.close()
