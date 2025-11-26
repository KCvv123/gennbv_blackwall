
import torch
import os
import sys
import numpy as np
import argparse

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from isaaclab.app import AppLauncher

def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Debug GenNBV Reconstruction")
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args()
    
    # Force-enable headless rendering + cameras for server runs
    args_cli.headless = True
    args_cli.enable_cameras = True
    args_cli.no_window = True
    args_cli.experience = ""  # let AppLauncher pick headless rendering kit
    
    # Launch Isaac Sim with headless renderer for server environments
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app
    import carb
    settings = carb.settings.get_settings()
    settings.set_bool("/app/window/drawMouse", False)
    settings.set_bool("/rtx/raytracing/enabled", False)
    settings.set_bool("/rtx/post/enabled", False)
    settings.set_bool("/rtx/indirectDiffuse/enabled", False)
    settings.set_bool("/rtx/reflections/enabled", False)
    settings.set_bool("/rtx/instancedLights/enabled", False)
    settings.set_bool("/rtx/translucency/enabled", False)

    # Clear stage to avoid duplicate prims from previous runs
    import omni.usd
    usd_context = omni.usd.get_context()
    usd_context.new_stage()

    # Import env after launching app
    from gennbv_lab.env.gennbv_config import GenNBVEnvCfg
    from gennbv_lab.env.gennbv_env import GenNBVEnv

    print("[INFO] Starting Debug Script for GenNBV Reconstruction")
    
    # Configure environment
    env_cfg = GenNBVEnvCfg()
    env_cfg.scene.num_envs = 4 # Small number for debugging
    env_cfg.scene_offset = 0
    
    # Create environment
    print(f"[INFO] Creating environment with {env_cfg.scene.num_envs} envs...")
    env = GenNBVEnv(cfg=env_cfg, render_mode=None)
    
    # Reset
    print("[INFO] Resetting environment...")
    obs, _ = env.reset()
    print("[INFO] reset returned")
    
    # Check sensors
    print(f"[DEBUG] Checking sensors...")
    if hasattr(env.scene, "sensors") and "camera" in env.scene.sensors:
        print("[PASS] env.scene.sensors['camera'] exists.")
    elif hasattr(env.scene, "camera"):
        print("[WARN] env.scene.sensors['camera'] NOT found, but env.scene.camera exists.")
    else:
        print("[FAIL] Camera sensor not found in scene!")
        
    # Pre-allocate actions
    # 6D: [x, y, z, yaw, pitch, roll]
    # Ranges: 0-80, 0-80, 0-50, 0, 0-12, 0-12
    actions = torch.zeros((env.num_envs, 6), device=env.device, dtype=torch.float32)
    actions[:, 0] = 40.0 # Middle X
    actions[:, 1] = 40.0 # Middle Y
    actions[:, 2] = 10.0 # Within grid Z
    actions[:, 4] = 0.0  # Pitch index -> -0.5*pi (looking downward)
        
    # Step loop
    print("[INFO] Stepping environment...")
    for i in range(10):
        obs, rew, terminated, truncated, info = env.step(actions)
        
        # Debug Prints
        print(f"\n--- Step {i} ---")
        
        # 1. Check Depth
        if hasattr(env.scene, "sensors") and "camera" in env.scene.sensors:
            try:
                depth = env.scene.sensors["camera"].data.output["distance_to_image_plane"]
            except RuntimeError as err:
                print(f"[Depth] Camera buffer not ready: {err}")
                depth = None
            if depth is not None:
                if depth.dim() == 4 and depth.shape[-1] == 1:
                    depth = depth.squeeze(-1)
                # Clamp like env coverage
                depth = torch.nan_to_num(depth, nan=0.0, posinf=env.max_depth_distance, neginf=0.0)
                depth = torch.clamp(depth, min=0.0, max=env.max_depth_distance)
                print(f"[Depth] Shape: {depth.shape}")
                print(f"[Depth] Min: {depth.min().item():.4f}, Max: {depth.max().item():.4f}, Mean: {depth.mean().item():.4f}")
                valid_mask = depth > 0.0
                print(f"[Depth] Valid pixels: {valid_mask.sum().item()} / {depth.numel()} ({valid_mask.float().mean().item()*100:.2f}%)")
        
        # 2. Check Prob Grid
        prob_sum = env.prob_grid.abs().sum().item()
        prob_nonzero = (env.prob_grid != 0).sum().item()
        print(f"[ProbGrid] Abs Sum: {prob_sum:.4f}, Non-zero voxels: {prob_nonzero}")
        
        # 3. Check Scanned GT Grid
        scanned_sum = env.scanned_gt_grid[..., 3].sum().item()
        print(f"[ScannedGT] Occupancy Sum: {scanned_sum:.4f}")
        
        # 4. Check Coverage Ratio
        coverage = env.get_coverage_ratio()
        print(f"[Coverage] Mean Ratio: {coverage.mean().item():.4f}")
        print(f"[Coverage] Per Env: {coverage.tolist()}")
        
    print("[INFO] Debugging Complete.")
    env.close()
    simulation_app.close()

if __name__ == "__main__":
    main()
