"""Custom termination terms for GenNBV environment."""

import torch
from isaaclab.envs import ManagerBasedRLEnv


def episode_timeout(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Termination based on episode length reaching maximum.
    
    Args:
        env: The environment instance
        
    Returns:
        Boolean tensor indicating which environments have timed out, shape (num_envs,)
    """
    return env.episode_length_buf >= env.max_episode_length
