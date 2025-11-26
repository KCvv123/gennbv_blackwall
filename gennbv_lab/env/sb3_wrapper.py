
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
        
        # Define observation space (Flattened: Action History + Voxel Grid)
        # Action History: buffer_size * action_dim = 4 * 5 = 20
        # Voxel Grid: 8000
        # Total: 8020
        self.obs_dim = 20 + 8000
        
        # SB3 expects a Box space
        observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        
        # Action space (5D continuous)
        action_space = env.action_space
        if hasattr(action_space, 'shape'):
             action_space = gym.spaces.Box(
                low=action_space.low,
                high=action_space.high,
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
        
        Concatenates 'action_history_obs' and 'voxel_grid' in that order.
        """
        policy_obs = obs_dict["policy"]
        
        # Check if keys exist
        if "action_history_obs" not in policy_obs or "voxel_grid" not in policy_obs:
            # Fallback if concatenation is still enabled in config (should be disabled)
            # If enabled, policy_obs is a tensor, and we can't extract keys.
            # But we disabled it in config.
            raise ValueError(f"Missing keys in observation dict. Available: {policy_obs.keys()}")
            
        action_history = policy_obs["action_history_obs"]
        voxel_grid = policy_obs["voxel_grid"]
        
        # Flatten if not already flattened
        if action_history.ndim > 2:
            action_history = action_history.reshape(self.num_envs, -1)
        if voxel_grid.ndim > 2:
            voxel_grid = voxel_grid.reshape(self.num_envs, -1)
            
        # Concatenate: [num_envs, 20 + 8000]
        flat_obs = torch.cat([action_history, voxel_grid], dim=-1)
        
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
