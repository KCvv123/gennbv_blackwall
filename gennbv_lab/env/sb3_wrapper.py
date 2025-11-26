
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv
from isaaclab.envs import ManagerBasedRLEnv

class SB3VecEnvWrapper(VecEnv):
    """Wrapper to make Isaac Lab environment compatible with Stable-Baselines3 PPO.
    
    Inherits from VecEnv to properly handle vectorization.
    Flattens specific observation terms for Hybrid_Encoder.
    """
    
    def __init__(self, env: ManagerBasedRLEnv):
        self.env = env
        self.device = env.device
        self.num_envs = env.num_envs
        # Expose envs list for callbacks that expect VecEnv structure
        self.envs = [env]
        
        # Define observation space (Flattened: Action History + Voxel Grid + Grayscale History)
        # Action History: buffer_size * action_dim = 100 * 6 = 600
        # Voxel Grid: 8000
        # Grayscale History: buffer_size * H * W = 100 * 64 * 64 = 409600
        # Total: 600 + 8000 + 409600 = 418200
        self.obs_dim = 600 + 8000 + 409600
        
        # SB3 expects a Box space
        observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        
        # Action space (5D continuous)
        action_space = env.action_space
            # SB3 requires finite bounds.
            # We explicitly set the bounds to match the "Dense Discrete" index ranges from the original GenNBV paper.
            # Indices: [x, y, z, yaw, pitch, roll]
            # Ranges: x:0-80, y:0-80, z:0-50, yaw:0-0, pitch:0-12, roll:0-12
            low = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            high = np.array([80.0, 80.0, 50.0, 0.0, 12.0, 12.0], dtype=np.float32)
            
            action_space = gym.spaces.Box(
                low=low,
                high=high,
                shape=action_space.shape,
                dtype=np.float32
            )
        
        # Initialize VecEnv
        super().__init__(self.num_envs, observation_space, action_space)
        
        # Buffers for episodic info
        self._ep_rew_buf = np.zeros(self.num_envs)
        self._ep_len_buf = np.zeros(self.num_envs)
        
    def reset(self):
        obs_dict, _ = self.env.reset()
        # Reset buffers
        self._ep_rew_buf = np.zeros(self.num_envs)
        self._ep_len_buf = np.zeros(self.num_envs)
        return self._flatten_obs(obs_dict).cpu().numpy()
    
    def step_async(self, actions):
        # Convert numpy actions to torch
        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions).to(self.device)
        self._async_actions = actions
        
    def step_wait(self):
        # Execute step
        obs_dict, rew, terminated, truncated, extras = self.env.step(self._async_actions)
        
        # Flatten obs
        obs = self._flatten_obs(obs_dict)
        
        # Convert to numpy for SB3
        obs_np = obs.cpu().numpy()
        rew_np = rew.cpu().numpy()
        terminated_np = terminated.cpu().numpy()
        truncated_np = truncated.cpu().numpy()
        dones_np = terminated_np | truncated_np
        
        # Update episodic info
        self._ep_rew_buf += rew_np
        self._ep_len_buf += 1
        
        # Create infos list
        infos = [{} for _ in range(self.num_envs)]
        reset_ids = dones_np.nonzero()[0]
        
        for idx in range(self.num_envs):
            if idx in reset_ids:
                infos[idx]["episode"] = {
                    "r": self._ep_rew_buf[idx],
                    "l": self._ep_len_buf[idx]
                }
                infos[idx]["terminal_observation"] = obs_np[idx]
                
                # Reset buffers for this env
                self._ep_rew_buf[idx] = 0
                self._ep_len_buf[idx] = 0
            else:
                infos[idx]["episode"] = None
                
            infos[idx]["TimeLimit.truncated"] = truncated_np[idx] and not terminated_np[idx]
            
        return obs_np, rew_np, dones_np, infos
    
    def _flatten_obs(self, obs_dict):
        """Flatten observation dictionary to tensor.
        
        Concatenates 'action_history_obs', 'voxel_grid', 'state_rgb' in that order.
        """
        policy_obs = obs_dict["policy"]
        
        # Check if keys exist
        required_keys = ["action_history_obs", "voxel_grid", "state_rgb"]
        for key in required_keys:
            if key not in policy_obs:
                raise ValueError(f"Missing key '{key}' in observation dict. Available: {policy_obs.keys()}")
            
        action_history = policy_obs["action_history_obs"]
        voxel_grid = policy_obs["voxel_grid"]
        state_rgb = policy_obs["state_rgb"]
        
        # Flatten if not already flattened
        if action_history.ndim > 2:
            action_history = action_history.reshape(self.num_envs, -1)
        if voxel_grid.ndim > 2:
            voxel_grid = voxel_grid.reshape(self.num_envs, -1)
        if state_rgb.ndim > 2:
            state_rgb = state_rgb.reshape(self.num_envs, -1)
            
        # Concatenate: [num_envs, 500 + 8000 + 409600]
        flat_obs = torch.cat([action_history, voxel_grid, state_rgb], dim=-1)
        
        return flat_obs
    
    def close(self):
        self.env.close()
        
    def get_attr(self, attr_name, indices=None):
        return [getattr(self.env, attr_name)] * self.num_envs
        
    def set_attr(self, attr_name, value, indices=None):
        pass
        
    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        pass
        
    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
