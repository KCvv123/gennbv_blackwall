"""
Training script for GenNBV using PPO (rsl_rl).
"""

import argparse
import os
import torch
from datetime import datetime

# Isaac Lab imports
from isaaclab.app import AppLauncher

# Parse arguments
parser = argparse.ArgumentParser(description="Train GenNBV agent with PPO.")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments to simulate.")
parser.add_argument("--seed", type=int, default=42, help="Seed for random number generator.")
parser.add_argument("--headless", action="store_true", default=False, help="Force display off at all times.")
parser.add_argument("--enable_cameras", action="store_true", default=False, help="Enable cameras (slower).")
parser.add_argument("--scene_offset", type=int, default=0, help="Offset for scene ID selection (for batch training).")
parser.add_argument("--experiment_name", type=str, default="gennbv_ppo", help="Name of the experiment to run or load.")
parser.add_argument("--load_run", type=str, default="-1", help="Name of the run to load when resume=True. If -1: will load the last run.")
parser.add_argument("--checkpoint", type=str, default="-1", help="Checkpoint number to load. If -1: will load the last checkpoint.")
parser.add_argument("--max_iterations", type=int, default=1500, help="Number of training iterations.")
args_cli = parser.parse_args()

# Launch Isaac Sim
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# Apply RTX rendering optimizations for large scenes
import carb
settings = carb.settings.get_settings()
# Enable bindless textures to reduce descriptor set usage
settings.set_bool("/rtx/material/bindlessTextures", True)
settings.set_bool("/rtx/hydra/material/bindlessTextures", True)
# Increase maximum number of textures
settings.set_int("/rtx/sceneDb/maxTextures", 16384)

# Force "Eco Mode" / Rasterization-like behavior by disabling expensive RTX features
settings.set_bool("/rtx/raytracing/enabled", False)  # Disable Ray Tracing
settings.set_bool("/rtx/directLighting/enabled", True) # Enable direct lighting (User suggestion: keep direct light)
settings.set_bool("/rtx/indirectDiffuse/enabled", False) # Disable GI
settings.set_bool("/rtx/reflections/enabled", False) # Disable reflections
settings.set_bool("/rtx/post/enabled", False) # Disable post-processing
settings.set_bool("/rtx/shadows/enabled", False) # Disable shadows
settings.set_bool("/rtx/translucency/enabled", False) # Disable translucency

# Increase descriptor pool size manually as a last resort
# Stable config for 64 envs
settings.set_int("/rtx/hydra/descriptorPoolSize", 100000)
settings.set_int("/rtx/descriptorSets/maxCount", 100000)
settings.set_int("/rtx/descriptorSets/poolSize", 100000)
settings.set_int("/rtx/descriptorSets/reservedPoolSize", 100000)

print("[GenNBV] Optimization applied: Bindless=ON, Pool=100k, RayTracing=OFF")

# Import extensions after launching app
import isaaclab.sim as sim_utils
# from isaaclab.envs import RslRlVecEnvWrapper # Removed due to ImportError
from rsl_rl.runners import OnPolicyRunner

from gennbv_lab.env.gennbv_config import GenNBVEnvCfg
from gennbv_lab.env.gennbv_env import GenNBVEnv

class RslRlVecEnvWrapper:
    """Wrapper for rsl_rl to handle Isaac Lab environments."""
    def __init__(self, env):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        # Get observation and action dimensions
        # Check if group_obs_dim exists (ManagerBasedRLEnv)
        if hasattr(env, "observation_manager"):
            self.num_obs = env.observation_manager.group_obs_dim["policy"][0]
        else:
            # Fallback or direct access
            self.num_obs = env.observation_space["policy"].shape[0]
            
        self.num_actions = env.action_manager.total_action_dim
        
        # rsl_rl expects these properties
        self.observation_space = env.observation_space["policy"]
        self.action_space = env.action_space
        self.num_privileged_obs = None # No privileged observations for now

    def step(self, actions):
        obs, rew, terminated, truncated, infos = self.env.step(actions)
        dones = terminated | truncated
        # Extract policy observations
        return obs["policy"], rew, dones, infos

    def reset(self):
        obs, _ = self.env.reset()
        return obs["policy"]

    def get_observations(self):
        # Return current policy observations
        # If env stores them, return directly. Otherwise compute.
        # GenNBVEnv returns dict.
        # We can try to get it from the last step or compute it.
        # For efficiency, we assume step() was called. 
        # But rsl_rl might call this at start.
        if hasattr(self.env, "observation_manager"):
             return self.env.observation_manager.compute()["policy"]
        return torch.zeros(self.num_envs, self.num_obs, device=self.device)
    
    def get_privileged_observations(self):
        return None

    @property
    def episode_length_buf(self):
        return self.env.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.env.episode_length_buf = value

    @property
    def max_episode_length(self):
        return self.env.max_episode_length

    def close(self):
        self.env.close()

def main():
    """Train the agent."""
    # Configure environment
    env_cfg = GenNBVEnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.scene_offset = args_cli.scene_offset # Apply scene offset
    
    # Enable cameras if requested (override config)
    if args_cli.enable_cameras:
        # Cameras are already defined in config, but we ensure they are active
        pass
    
    # Create environment
    print(f"[INFO] Creating environment with {env_cfg.scene.num_envs} envs...")
    env = GenNBVEnv(cfg=env_cfg, render_mode="rgb_array" if not args_cli.headless else None)
    
    # Wrap for rsl_rl
    # RslRlVecEnvWrapper expects the environment to return a dictionary of observations
    # and handles extracting the "policy" key.
    env = RslRlVecEnvWrapper(env)
    
    # PPO Configuration
    agent_cfg = {
        "runner": {
            "policy_class_name": "ActorCritic",
            "algorithm_class_name": "PPO",
            "num_steps_per_env": 24, # Horizon length
            "empirical_normalization": True, # Normalize observations
            "max_iterations": args_cli.max_iterations,  # Total training iterations
            "save_interval": 50,
            "experiment_name": args_cli.experiment_name,
            "run_name": datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
            "resume": args_cli.load_run != "-1", # Resume if load_run is specified
            "load_run": args_cli.load_run,
            "checkpoint": int(args_cli.checkpoint), # Convert to int
            "resume_path": None,
        },
        "policy": {
            "init_noise_std": 1.0,
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "activation": "elu",
        },
        "algorithm": {
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.01,
            "num_learning_epochs": 5,
            "num_mini_batches": 4, # Mini-batches per epoch
            "learning_rate": 1.0e-3,
            "schedule": "adaptive", # Adaptive learning rate
            "gamma": 0.99,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
        "seed": args_cli.seed,
    }
    
    # Create log directory
    # Create log directory relative to this script to ensure it's in the mounted volume
    # Script is in /workspace/GenNBV/gennbv_lab/train_ppo.py
    # Logs should be in /workspace/GenNBV/logs
    script_dir = os.path.dirname(os.path.abspath(__file__)) # .../gennbv_lab
    project_root = os.path.dirname(script_dir) # .../GenNBV
    log_dir = os.path.join(project_root, "logs", agent_cfg["runner"]["experiment_name"], agent_cfg["runner"]["run_name"])
    print(f"[INFO] Logging to: {log_dir}")
    
    # Create runner
    runner = OnPolicyRunner(env, agent_cfg, log_dir=log_dir, device=env.device)
    
    # Start training
    print("[INFO] Starting training...")
    runner.learn(num_learning_iterations=agent_cfg["runner"]["max_iterations"], init_at_random_ep_len=True)
    
    print("[INFO] Training complete.")
    env.close()
    
    # Force exit to avoid Omniverse shutdown hang
    # sys.exit() can be caught or trigger cleanup handlers that hang.
    # os._exit() kills the process immediately.
    os._exit(0)

if __name__ == "__main__":
    main()
    # simulation_app.close() # Unreachable due to sys.exit(), but kept for reference
