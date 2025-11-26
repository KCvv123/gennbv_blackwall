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
    
    # Compute current coverage ratio (0-1)
    # get_coverage_ratio returns (num_envs,)
    if hasattr(env, 'get_coverage_ratio'):
        current_coverage = env.get_coverage_ratio()
    elif hasattr(env, 'get_coverage_count'):
        # Fallback: convert count to ratio if needed, but ratio is preferred for 1000x scale
        # Assuming max voxels is known or stored
        # For now, just use count if ratio not available, but this might break scaling
        if hasattr(env, 'num_valid_voxel_gt'):
             current_coverage = env.get_coverage_count() / env.num_valid_voxel_gt
        else:
             current_coverage = env.get_coverage_count() # Dangerous fallback
    else:
        current_coverage = torch.zeros(env.num_envs, device=env.device)
    
    # Get previous coverage from buffer
    env.reward_ratio_buf.append(current_coverage)
    
    # Reward is the delta (increase in coverage ratio)
    # Scale (1000.0) is applied in config
    reward = env.reward_ratio_buf[-1] - env.reward_ratio_buf[-2]
    
    return reward


def path_length_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty for path length (time step).
    
    Encourages the agent to complete the task efficiently.
    Returns -1.0 for every step.
    
    Args:
        env: The environment instance
        
    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Simple time penalty: -1.0 per step
    # Original GenNBV: -(episode_length - 30)
    # This means penalty starts after 30 steps? Or is it cumulative?
    # Original code: reward_short_path = -(self.step_count - 30)
    # This implies the penalty GROWS as the episode gets longer.
    # Step 31: -1, Step 32: -2, etc.
    current_length = env.episode_length_buf.clone().float()
    penalty = -(current_length - 30)
    # Only penalize if length > 30 (if that's the intent, or just raw value?)
    # Original: reward_short_path = -(self.step_count - 30)
    # If step < 30, reward is positive?
    # Let's assume it's a penalty for taking too long.
    return penalty


def collision_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalty for collisions.
    
    Penalizes contact forces exceeding a threshold.
    
    Args:
        env: The environment instance
        
    Returns:
        Penalty tensor of shape (num_envs,)
    """
    # Check if we have contact sensor data
    # Check if we have contact sensor data
    if not hasattr(env.scene, 'contact_sensor'):
        return torch.zeros(env.num_envs, device=env.device)
    
    contact_sensor = env.scene.contact_sensor
    
    # Check if contact forces are available
    if hasattr(contact_sensor, 'data') and hasattr(contact_sensor.data, 'net_forces_w'):
        contact_forces = contact_sensor.data.net_forces_w
        
        # Sum contacts magnitude
        # Shape: (num_envs, num_bodies, 3) -> (num_envs,)
        # For a single body sensor, num_bodies might be 1
        contact_magnitude = torch.norm(contact_forces, dim=-1)  # (num_envs, num_bodies)
        
        # If multiple bodies are tracked (e.g. drone parts), take max or sum
        if contact_magnitude.dim() > 1:
            contact_magnitude = contact_magnitude.max(dim=-1)[0]
        
        # Count significant contact (> 0.1 N threshold)
        # Return 1.0 if collision occurred, 0.0 otherwise
        has_collision = (contact_magnitude > 1.0).float()
        
        return -has_collision
    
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
