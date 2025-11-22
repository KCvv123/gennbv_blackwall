import argparse
import torch
import os
import time
import isaacsim
from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Evaluate GenNBV and save visualization data.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments.")
parser.add_argument("--output_dir", type=str, default="eval_output", help="Directory to save output.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.envs import ManagerBasedRLEnv
from gennbv_lab.env.gennbv_config import GenNBVEnvCfg

def main():
    # Create output directory
    os.makedirs(args_cli.output_dir, exist_ok=True)
    
    # Create environment configuration
    env_cfg = GenNBVEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    
    # Create environment
    env = ManagerBasedRLEnv(cfg=env_cfg)
    
    # Create images and depth directory
    images_dir = os.path.join(args_cli.output_dir, "images")
    depths_dir = os.path.join(args_cli.output_dir, "depths")
    poses_dir = os.path.join(args_cli.output_dir, "poses")
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(depths_dir, exist_ok=True)
    os.makedirs(poses_dir, exist_ok=True)
    
    from PIL import Image
    import numpy as np

    print("Resetting environment...")
    obs, _ = env.reset()
    
    # Run for a few steps
    print("Running evaluation steps...")
    start_time = time.time()
    
    # Create CSV for metrics
    import csv
    csv_path = os.path.join(args_cli.output_dir, "eval_metrics.csv")
    csv_file = open(csv_path, mode='w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["step", "duration_seconds"])

    for i in range(20):
        step_start = time.time()
        
        # Random actions
        actions = torch.zeros((env.num_envs, 4), device=env.device) 
        # Move up slightly
        actions[:, 2] = 0.1
        
        obs, rew, terminated, truncated, info = env.step(actions)
        
        # Save RGB image
        rgb_tensor = env.get_camera_images()
        if rgb_tensor is not None:
            # Assuming single env for eval usually, but handle batch
            # rgb_tensor: [num_envs, H, W, 4] or [num_envs, H, W, 3]
            for env_idx in range(env.num_envs):
                # Convert to numpy and save
                img_tensor = rgb_tensor[env_idx].cpu().numpy()
                
                # Handle RGBA -> RGB if needed
                if img_tensor.shape[-1] == 4:
                    img_tensor = img_tensor[..., :3]
                    
                # Ensure uint8
                if img_tensor.dtype != np.uint8:
                     # If float [0,1], scale to 255
                    if img_tensor.max() <= 1.0:
                        img_tensor = (img_tensor * 255).astype(np.uint8)
                    else:
                        img_tensor = img_tensor.astype(np.uint8)
                
                img = Image.fromarray(img_tensor)
                # Save with step index
                img_path = os.path.join(images_dir, f"env{env_idx}_step{i:04d}.png")
                img.save(img_path)

        # Save Depth image
        depth_tensor = env.get_camera_depth()
        if depth_tensor is not None:
            for env_idx in range(env.num_envs):
                depth_data = depth_tensor[env_idx].cpu().numpy() # [H, W, 1]
                
                # Save raw numpy for precision (best for 3DGS back-projection)
                npy_path = os.path.join(depths_dir, f"env{env_idx}_step{i:04d}.npy")
                np.save(npy_path, depth_data)
                
                # Save visualization png (normalized)
                depth_vis = depth_data.squeeze()
                if depth_vis.max() > 0:
                    depth_vis = (depth_vis / depth_vis.max() * 255).astype(np.uint8)
                else:
                    depth_vis = depth_vis.astype(np.uint8)
                
                img_depth = Image.fromarray(depth_vis)
                img_depth_path = os.path.join(depths_dir, f"env{env_idx}_step{i:04d}.png")
                img_depth.save(img_depth_path)

        # Save Camera Pose
        pos, quat = env.get_camera_pose()
        if pos is not None and quat is not None:
            for env_idx in range(env.num_envs):
                # Save as [x, y, z, w, x, y, z] (pos + quat)
                # Note: Isaac Lab quat is usually (w, x, y, z), check convention if needed for 3DGS
                # Here we save raw data
                pose_data = np.concatenate([pos[env_idx].cpu().numpy(), quat[env_idx].cpu().numpy()])
                
                pose_path = os.path.join(poses_dir, f"env{env_idx}_step{i:04d}.npy")
                np.save(pose_path, pose_data)
                
        step_end = time.time()
        duration = step_end - step_start
        print(f"Step {i} completed in {duration:.4f}s")
        csv_writer.writerow([i, duration])
        
    csv_file.close()
    total_time = time.time() - start_time
    print(f"Evaluation complete. Total time: {total_time:.2f}s")
    print(f"Average time per step: {total_time/20:.4f}s")
    print(f"Metrics saved to {csv_path}")

    # Save data for visualization
    print("Saving visualization data...")
    
    # Access the internal environment to get the grids
    # Note: ManagerBasedRLEnv wraps the actual env logic? 
    # No, GenNBVEnv IS the ManagerBasedRLEnv subclass.
    
    if hasattr(env, 'scanned_gt_grid'):
        torch.save(env.scanned_gt_grid, os.path.join(args_cli.output_dir, "scanned_gt_grid.pt"))
        print(f"Saved scanned_gt_grid to {os.path.join(args_cli.output_dir, 'scanned_gt_grid.pt')}")
        
    if hasattr(env, 'prob_grid'):
        torch.save(env.prob_grid, os.path.join(args_cli.output_dir, "prob_grid.pt"))
        print(f"Saved prob_grid to {os.path.join(args_cli.output_dir, 'prob_grid.pt')}")
        
    if hasattr(env, 'grid_gt'):
        torch.save(env.grid_gt, os.path.join(args_cli.output_dir, "grid_gt.pt"))
        print(f"Saved grid_gt to {os.path.join(args_cli.output_dir, 'grid_gt.pt')}")

    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()
