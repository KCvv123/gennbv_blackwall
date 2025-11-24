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
with open("debug_status.txt", "a") as f:
    f.write(f"[{time.time()}] Initializing AppLauncher...\n")
app_launcher = AppLauncher(args_cli)
with open("debug_status.txt", "a") as f:
    f.write(f"[{time.time()}] AppLauncher initialized. Starting simulation app...\n")
simulation_app = app_launcher.app

# Import extensions after launching app
with open("debug_status.txt", "a") as f:
    f.write(f"[{time.time()}] App launched successfully. Importing extensions...\n")
import torch
from isaaclab.envs import ManagerBasedRLEnv
from gennbv_lab.env.gennbv_config import GenNBVEnvCfg

def main():
    """Train the agent."""
    # Create environment configuration
    env_cfg = GenNBVEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    # Create environment
    print(f"[INFO] Creating environment with {env_cfg.scene.num_envs} envs...", flush=True)
    try:
        env = ManagerBasedRLEnv(cfg=env_cfg, device=args_cli.device)
    except RuntimeError as e:
        if "articulation" in str(e).lower():
            print(f"\n[ERROR] Articulation error: {e}\n", flush=True)
            print("[DEBUG] Printing USD stage hierarchy:", flush=True)
            # Use Omni USD API to print stage
            import omni.usd
            from pxr import Usd
            stage = omni.usd.get_context().get_stage()
            
            def print_prim_tree(prim, indent=0):
                """Recursively print prim hierarchy"""
                prefix = "  " * indent
                type_name = prim.GetTypeName()
                has_articulation = prim.HasAPI("PhysxSchemaPhysxArticulationAPI")
                marker = " [ARTICULATION]" if has_articulation else ""
                print(f"{prefix}{prim.GetPath()} ({type_name}){marker}", flush=True)
                for child in prim.GetChildren():
                    print_prim_tree(child, indent + 1)
            
            # Print from /World/envs
            world_prim = stage.GetPrimAtPath("/World/envs/env_0")
            if world_prim:
                print_prim_tree(world_prim)
            print("\n", flush=True)
        raise e
    
    # Reset environment
    obs, _ = env.reset()
    
    # Training loop (placeholder)
    print("Starting training loop...")
    start_time = time.time()
    step_start_time = start_time
    
    # Open CSV for logging
    import csv
    csv_path = "training_metrics.csv"
    csv_file = open(csv_path, mode='w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["step", "reward_mean", "fps", "time_elapsed"])
    
    # Create checkpoints directory
    import os
    checkpoints_dir = "checkpoints"
    os.makedirs(checkpoints_dir, exist_ok=True)
    
    for i in range(100):
        # Temporary: Send zero-dimensional actions since ActionsCfg is empty
        # TODO: Implement proper action handling in GenNBVEnv
        actions = torch.zeros((env.num_envs, 0), device=env.device)
        
        # Step environment
        obs, rew, terminated, truncated, info = env.step(actions)
        
        if i % 10 == 0:
            current_time = time.time()
            step_time = current_time - step_start_time
            fps = (10 * env.num_envs) / step_time if step_time > 0 else 0
            elapsed = current_time - start_time
            
            print(f"Step {i}: Reward mean = {rew.mean().item():.4f}, FPS = {fps:.1f}")
            csv_writer.writerow([i, rew.mean().item(), fps, elapsed])
            csv_file.flush() # Ensure data is written
            
            step_start_time = current_time
            
        # Save checkpoint every 50 steps
        if i % 50 == 0:
            ckpt_path = os.path.join(checkpoints_dir, f"model_{i}.pt")
            # Placeholder checkpoint data
            # In a real RL loop, you would save: 'model_state_dict': agent.state_dict(), 'optimizer_state_dict': optimizer.state_dict()
            torch.save({
                'step': i,
                'model_state_dict': "dummy_state_dict", # Replace with actual model state
                'optimizer_state_dict': "dummy_optimizer_state_dict" # Replace with actual optimizer state
            }, ckpt_path)
            print(f"Saved checkpoint to {ckpt_path}")
            
    total_time = time.time() - start_time
    print(f"Training complete. Total time: {total_time:.2f}s")
    print(f"Metrics saved to {csv_path}")
    csv_file.close()
    
    # Save final checkpoint
    final_ckpt_path = os.path.join(checkpoints_dir, "model_final.pt")
    torch.save({
        'step': 100,
        'model_state_dict': "dummy_state_dict",
        'optimizer_state_dict': "dummy_optimizer_state_dict"
    }, final_ckpt_path)
    print(f"Saved final checkpoint to {final_ckpt_path}")
            
    # Close environment
    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
