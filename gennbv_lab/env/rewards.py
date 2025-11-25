"""Custom reward terms for NBV-specific tasks."""

import torch
from isaaclab.managers import RewardTermCfg
from isaaclab.envs import ManagerBasedRLEnv


def surface_coverage_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward for increasing surface coverage.
    
    Computes the increase in voxel coverage from the previous step.
    
    Args:
        env: The environment instance (must be GenNBVEnv)
        
    Returns:
        Reward tensor of shape (num_envs,)
    """
    if not hasattr(env, 'reward_ratio_buf') or not hasattr(env, 'scanned_gt_grid'):
        # Fallback if env doesn't have NBV buffers
        return torch.zeros(env.num_envs, device=env.device)
    
    # Compute current coverage ratio
    if hasattr(env, 'num_valid_voxel_gt') and env.num_valid_voxel_gt > 0:
        current_coverage = env.scanned_gt_grid[..., 3].sum() / env.num_valid_voxel_gt
    else:
        current_coverage = torch.zeros(1, device=env.device)
    
    # Get previous coverage from buffer
    env.reward_ratio_buf.append(current_coverage.unsqueeze(0).repeat(env.num_envs))
    
    # Reward is the delta (increase in coverage)
    reward = env.reward_ratio_buf[-1] - env.reward_ratio_buf[-2]
    
    return reward


def path_length_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty for long paths.
    
    Encourages the agent to complete the task efficiently.
    
    Args:
        env: The environment instance
        
    Returns:
        Penalty tensor of shape (num_envs,)
    """
    current_length = env.episode_length_buf.clone().float()
    
    # Penalize steps beyond 30 (configurable threshold)
    extra_steps = torch.clamp(current_length - 30, min=0, max=2)
    
    return -extra_steps


def collision_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty for collisions.
    
    Penalizes contact forces exceeding a threshold.
    
    Args:
        env: The environment instance
        
    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Check if we have contact sensor data
    if not hasattr(env.scene, 'drone'):
        return torch.zeros(env.num_envs, device=env.device)
    
    drone = env.scene.drone
    
    # Check if contact forces are available
    if hasattr(drone, 'data') and hasattr(drone.data, 'net_contact_forces'):
        contact_forces = drone.data.net_contact_forces
        
        # Sum contacts across all bodies
        # Shape: (num_envs, num_bodies, 3) -> (num_envs,)
        contact_magnitude = torch.norm(contact_forces, dim=-1)  # (num_envs, num_bodies)
        
        # Count bodies with significant contact (> 0.1 N threshold)
        num_contacts = (contact_magnitude > 0.1).sum(dim=-1).float()
        
        return -num_contacts
    
    return torch.zeros(env.num_envs, device=env.device)


def termination_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty for early termination (not timeout).
    
    Args:
        env: The environment instance
        
    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Penalize episodes that terminated before max length
    premature_termination = env.termination_manager.dones & (~env.termination_manager.time_outs)
    
    return -premature_termination.float()


# Define configuration classes for easy use
class SurfaceCoverageRewardCfg(RewardTermCfg):
    """Configuration for surface coverage reward."""
    func: callable = surface_coverage_reward
    weight: float = 1.0


class PathLengthPenaltyCfg(RewardTermCfg):
    """Configuration for path length penalty."""
    func: callable = path_length_penalty
    weight: float = -0.1


class CollisionPenaltyCfg(RewardTermCfg):
    """Configuration for collision penalty."""
    func: callable = collision_penalty
    weight: float = -1.0


class TerminationPenaltyCfg(RewardTermCfg):
    """Configuration for termination penalty."""
    func: callable = termination_penalty
    weight: float = -10.0
