
"""
Training script for GenNBV using Stable-Baselines3 (Restoration Plan).
"""

import argparse
import os
import torch
import numpy as np
from datetime import datetime

# Isaac Lab imports
from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Train GenNBV agent with SB3.")
parser.add_argument("--num_envs", type=int, default=256, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=42, help="Seed for random number generator.")
parser.add_argument("--headless", action="store_true", default=False, help="Force display off at all times.")
parser.add_argument("--scene_offset", type=int, default=0, help="Offset for scene ID selection.")
parser.add_argument("--total_timesteps", type=int, default=1000000, help="Total timesteps for training.")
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
            state_input_shape=(100 * 5,),  # buffer_size(100) * action_dim(5)
            visual_input_shape=(100, 64, 64) # buffer_size(100), H, W
        )
    )
    
    # Create Log Dir
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs", "sb3_gennbv")
    os.makedirs(log_dir, exist_ok=True)
    
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        n_steps=128,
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
        device="cuda" # Force CUDA
    )
    
    # Callbacks
    checkpoint_callback = CheckpointCallback(save_freq=10000, save_path=os.path.join(log_dir, "models"), name_prefix="gennbv_sb3")
    
    print("[INFO] Starting training with SB3...")
    model.learn(total_timesteps=args_cli.total_timesteps, callback=checkpoint_callback)
    
    print("[INFO] Training complete.")
    model.save(os.path.join(log_dir, "final_model"))
    env.close()
    
    os._exit(0)

if __name__ == "__main__":
    main()
