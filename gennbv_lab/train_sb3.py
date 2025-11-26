
"""
Training script for GenNBV using Stable-Baselines3 (Restoration Plan).
"""

import argparse
import os
import torch
import numpy as np
import numpy as np
from datetime import datetime
import time

# Isaac Lab imports
from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Train GenNBV agent with SB3.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=42, help="Seed for random number generator.")
parser.add_argument("--headless", action="store_true", default=False, help="Force display off at all times.")
parser.add_argument("--scene_offset", type=int, default=0, help="Offset for scene ID selection.")
parser.add_argument("--max_iterations", type=int, default=1500, help="Total iterations for training.")
parser.add_argument("--experiment_name", type=str, default="gennbv_sb3", help="Name of the experiment.")
parser.add_argument("--load_run", type=str, default=None, help="Name of the run to load.")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint to load.")
parser.add_argument("--enable_cameras", action="store_true", default=False, help="Enable cameras (ignored, always enabled in config).")
args_cli = parser.parse_args()

# Launch Isaac Sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Apply RTX rendering optimizations (Same as before)
import carb
settings = carb.settings.get_settings()
settings.set_bool("/rtx/material/bindlessTextures", True)
settings.set_bool("/rtx/hydra/material/bindlessTextures", True)
settings.set_int("/rtx/sceneDb/maxTextures", 16384)
settings.set_bool("/rtx/raytracing/enabled", False)
settings.set_bool("/rtx/directLighting/enabled", True)
settings.set_bool("/rtx/indirectDiffuse/enabled", False)
settings.set_bool("/rtx/reflections/enabled", False)
settings.set_bool("/rtx/post/enabled", False)
settings.set_bool("/rtx/shadows/enabled", False)
settings.set_bool("/rtx/translucency/enabled", False)
settings.set_int("/rtx/hydra/descriptorPoolSize", 100000)
settings.set_int("/rtx/descriptorSets/maxCount", 100000)
settings.set_int("/rtx/descriptorSets/poolSize", 100000)
settings.set_int("/rtx/descriptorSets/reservedPoolSize", 100000)

# Import extensions after launching app
from gennbv_lab.env.gennbv_config import GenNBVEnvCfg
from gennbv_lab.env.gennbv_env import GenNBVEnv
from gennbv_lab.env.sb3_wrapper import SB3VecEnvWrapper
from gennbv_lab.network.hybrid_encoder import Hybrid_Encoder

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

def main():
    """Train the agent with SB3."""
    # Configure environment
    env_cfg = GenNBVEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene_offset = args_cli.scene_offset
    
    # Create environment
    print(f"[INFO] Creating environment with {env_cfg.scene.num_envs} envs...")
    env = GenNBVEnv(cfg=env_cfg, render_mode="rgb_array" if not args_cli.headless else None)
    
    # Wrap for SB3
    env = SB3VecEnvWrapper(env)
    
    # PPO Configuration (Matching original as close as possible)
    # Original:
    # lr=1e-4, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.8
    # n_steps=128, batch_size=128, n_epochs=5
    
    policy_kwargs = dict(
        features_extractor_class=Hybrid_Encoder,
        features_extractor_kwargs=dict(
            encoder_param={
                "hidden_shapes": [256, 256],
                "visual_dim": 256
            },
            net_param={
                "transformer_params": [[1, 256], [1, 256]],
                "append_hidden_shapes": [256, 256]
            },
            state_input_shape=(100 * 6,),  # buffer_size(100) * action_dim(6)
            visual_input_shape=(100, 64, 64) # buffer_size(100), H, W
        )
    )
    
    # Create Log Dir
    # Structure: logs/experiment_name/date_time
    # If loading, we might want to continue in same dir or new one?
    # Batch script expects logs/batchX/run_name
    
    base_log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
    exp_dir = os.path.join(base_log_dir, args_cli.experiment_name)
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(exp_dir, run_name)
    os.makedirs(log_dir, exist_ok=True)
    
    print(f"[INFO] Logging to {log_dir}")
    
    # Calculate total timesteps from max_iterations
    # 1 iteration = n_steps * num_envs
    n_steps = 128
    total_timesteps = args_cli.max_iterations * n_steps * args_cli.num_envs
    
    # Load model if requested
    model = None
    if args_cli.load_run:
        # Construct path to load
        # load_run is the run folder name, e.g. "2023-10-27_12-00-00"
        # We need to know which batch it was in? 
        # The batch script passes `logs/batchX/run_name` as load_run?
        # No, batch script passes `LATEST_RUN_B1` which is just the folder name.
        # But it says `Loading from logs/batch1/$LATEST_RUN_B1`.
        # The script passes `--load_run $LATEST_RUN_B1`.
        # Wait, `train_ppo.py` logic for loading is complex.
        # Let's look at how `train_ppo.py` handles it or just implement robust logic here.
        # The batch script assumes we know where to look.
        # But `train_sb3.py` doesn't know the previous batch name unless passed.
        # Actually, the batch script logic for `train_ppo.py` was:
        # `--load_run` passed the run name.
        # `train_ppo.py` likely searched in `logs`?
        # Let's simplify: Pass the FULL PATH to the checkpoint or run dir if possible.
        # But I can't change the batch script logic too much without breaking compatibility if I want to reuse variables.
        # However, I am rewriting the batch script calls anyway.
        
        # Let's assume `load_run` is the absolute path or relative path to the run directory.
        # In batch script: `LATEST_RUN_B1=$(ls -t logs/batch1 | head -n 1)` -> just the name.
        # So we need to find it.
        # But wait, batch 2 loads from batch 1.
        # If I am in batch 2, I need to know batch 1's name.
        # The batch script doesn't pass "batch1" to the python script.
        # It just passes `--load_run name`.
        # This implies `train_ppo.py` has some search logic or the batch script is insufficient.
        # Let's check `train_ppo.py` loading logic if I can... 
        # Actually, I'll just change the batch script to pass the FULL PATH to the model.
        # That is much safer.
        pass

    # Initialize model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        n_steps=n_steps,
        batch_size=128,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.8,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=log_dir,
        device="cuda"
    )
    
    if args_cli.load_run:
        # Assume load_run is the full path to the model file or directory
        model_path = args_cli.load_run
        if os.path.isdir(model_path):
             # Look for model.zip or similar
             # SB3 saves as .zip
             # Check for "final_model.zip"
             potential_model = os.path.join(model_path, "final_model.zip")
             if os.path.exists(potential_model):
                 model_path = potential_model
             else:
                 # Look for latest checkpoint
                 # ...
                 pass
        
        if os.path.exists(model_path):
            print(f"[INFO] Loading model from {model_path}")
            model.set_parameters(model_path)
        else:
            print(f"[WARNING] Model path {model_path} not found! Starting from scratch.")

    # Callbacks
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path=os.path.join(log_dir, "models"), name_prefix="gennbv_sb3")
    
    from gennbv_lab.logging_callback import ReconstructionCallBack
    recon_callback = ReconstructionCallBack(verbose=1, save_path=os.path.join(log_dir, "reconstructions"), log_freq=1000)
    
    # Create reconstruction dir
    os.makedirs(os.path.join(log_dir, "reconstructions"), exist_ok=True)
    
    print(f"[INFO] Starting training with SB3 for {total_timesteps} timesteps...")
    
    start_time = time.time()
    model.learn(total_timesteps=total_timesteps, callback=[checkpoint_callback, recon_callback])
    end_time = time.time()
    
    elapsed_seconds = end_time - start_time
    elapsed_hours = elapsed_seconds / 3600.0
    
    duration_msg = f"[INFO] Training took {elapsed_hours:.2f} hours ({elapsed_seconds:.1f} seconds)."
    print(duration_msg)
    
    # Save duration to log file
    with open(os.path.join(log_dir, "training_log.txt"), "a") as f:
        f.write(f"{datetime.now()}: {duration_msg}\n")
    
    print("[INFO] Training complete.")
    model.save(os.path.join(log_dir, "final_model"))
    env.close()
    
    os._exit(0)

if __name__ == "__main__":
    main()
