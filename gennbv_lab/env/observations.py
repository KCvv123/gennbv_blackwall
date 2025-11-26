"""Custom observation terms for camera data and NBV-specific observations."""

import torch
from isaaclab.managers import ObservationTermCfg, SceneEntityCfg
from isaaclab.envs import ManagerBasedRLEnv


def camera_depth_image(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Camera depth image observation.
    
    Args:
        env: The environment instance
        sensor_cfg: Configuration for the camera sensor
        
    Returns:
        Depth image tensor of shape (num_envs, height, width)
    """
    # Get the camera from scene
    camera = env.scene[sensor_cfg.name]
    
    # Get depth data
    if camera.data.output is not None and "distance_to_image_plane" in camera.data.output:
        depth = camera.data.output["distance_to_image_plane"]
        return depth.squeeze(-1) if depth.ndim == 4 else depth
    
    # Return zeros if no data available
    return torch.zeros((env.num_envs, 240, 320), device=env.device)


def camera_rgb_image(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Camera RGB image observation.
    
    Args:
        env: The environment instance
        sensor_cfg: Configuration for the camera sensor
        
    Returns:
        RGB image tensor of shape (num_envs, height, width, 3)
    """
    # Get the camera from scene
    camera = env.scene[sensor_cfg.name]
    
    # Get RGB data
    if camera.data.output is not None and "rgb" in camera.data.output:
        rgb = camera.data.output["rgb"]
        # RGB is typically (num_envs, H, W, 4) with RGBA
        return rgb[..., :3]  # Take only RGB channels
    
    # Return zeros if no data available
    return torch.zeros((env.num_envs, 240, 320, 3), device=env.device)


def stacked_depth_images(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, stack_size: int = 4) -> torch.Tensor:
    """Stacked depth images from buffer.
    
    Args:
        env: The environment instance
        sensor_cfg: Configuration for the camera sensor
        stack_size: Number of frames to stack
        
    Returns:
        Flattened stacked depth images of shape (num_envs, stack_size * height * width)
    """
    if not hasattr(env, 'depth_buffer'):
        # Fallback: return current depth repeated
        current_depth = camera_depth_image(env, sensor_cfg)
        stacked = current_depth.unsqueeze(1).repeat(1, stack_size, 1, 1)
    else:
        # Stack from buffer
        stacked = torch.stack(list(env.depth_buffer), dim=1)  # (num_envs, stack_size, H, W)
    
    # Flatten to (num_envs, stack_size * H * W) for concatenation with other observations
    flat_depth = stacked.reshape(env.num_envs, -1)
    # print(f"[DEBUG] stacked_depth shape: {flat_depth.shape}")
    return flat_depth


def stacked_grayscale_images(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = None, stack_size: int = 4) -> torch.Tensor:
    """Stacked grayscale images from buffer.
    
    Args:
        env: The environment instance
        sensor_cfg: Configuration for the camera sensor (unused, but required by signature)
        stack_size: Number of frames to stack
        
    Returns:
        Flattened stacked grayscale images of shape (num_envs, stack_size * height * width)
    """
    if not hasattr(env, 'grayscale_buffer'):
        # Fallback: return zeros
        # Assuming 64x64 resolution as per config
        return torch.zeros((env.num_envs, stack_size * 64 * 64), device=env.device)
    
    # Stack from buffer
    # buffer elements are [num_envs, 1, H, W]
    stacked = torch.stack(list(env.grayscale_buffer), dim=1)  # (num_envs, stack_size, 1, H, W)
    
    # Flatten to (num_envs, stack_size * 1 * H * W)
    flat_grayscale = stacked.reshape(env.num_envs, -1)
    # print(f"[DEBUG] stacked_grayscale shape: {flat_grayscale.shape}")
    return flat_grayscale


def action_history(env: ManagerBasedRLEnv, history_length: int = 100) -> torch.Tensor:
    """Action history from buffer.
    
    Args:
        env: The environment instance
        history_length: Number of past actions to include (default 100)
        
    Returns:
        Flattened action history of shape (num_envs, history_length * action_dim)
    """
    if not hasattr(env, 'action_history_buffer'):
        # Fallback: return zeros
        # Assuming 6D actions
        actual_history_length = getattr(env, 'buffer_size', history_length)
        return torch.zeros((env.num_envs, actual_history_length * 6), device=env.device)
    
    # Flatten history buffer
    # buffer shape: (num_envs, history_length, action_dim)
    history = torch.stack(list(env.action_history_buffer), dim=1)
    flat_history = history.view(env.num_envs, -1)
    # print(f"[DEBUG] action_history shape: {flat_history.shape}")
    return flat_history


def coverage_ratio_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Current coverage ratio observation.
    
    Args:
        env: The environment instance
        
    Returns:
        Coverage ratio for each environment, shape (num_envs, 1)
    """
    # During observation manager initialization, NBV buffers may not be ready yet
    # Return a placeholder that will be replaced after proper initialization
    if not hasattr(env, 'scanned_gt_grid') or env.scanned_gt_grid is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    
    if hasattr(env, 'get_coverage_ratio'):
        coverage = env.get_coverage_ratio()
        obs = coverage.unsqueeze(-1)
        # print(f"[DEBUG] coverage_ratio shape: {obs.shape}")
        return obs
    
    return torch.zeros((env.num_envs, 1), device=env.device)


def voxel_grid_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Observation of the scanned voxel grid.
    
    Returns:
        Flattened voxel grid occupancy (num_envs, 8000).
        Uses occ_grids_tri_cls {-1: Free, 0: Unknown, 1: Occupied}
    """
    # Check if env has tri-state grid
    if hasattr(env, 'occ_grids_tri_cls'):
        grid = env.occ_grids_tri_cls
        return grid.reshape(env.num_envs, -1)
        
    # Fallback to scanned_gt_grid if tri-state not available
    if hasattr(env, 'scanned_gt_grid'):
        # scanned_gt_grid: [num_envs, 20, 20, 20, 4]
        # We only need the occupancy channel (index 3)
        occupancy = env.scanned_gt_grid[..., 3]
        return occupancy.reshape(env.num_envs, -1)
    
    return torch.zeros((env.num_envs, 8000), device=env.device)


# Configuration classes
class CameraDepthObsCfg(ObservationTermCfg):
    """Configuration for depth image observation."""
    func: callable = camera_depth_image
    params: dict = {"sensor_cfg": SceneEntityCfg("camera")}


class CameraRGBObsCfg(ObservationTermCfg):
    """Configuration for RGB image observation."""
    func: callable = camera_rgb_image
    params: dict = {"sensor_cfg": SceneEntityCfg("camera")}


class StackedDepthObsCfg(ObservationTermCfg):
    """Configuration for stacked depth images."""
    func: callable = stacked_depth_images
    params: dict = {"sensor_cfg": SceneEntityCfg("camera"), "stack_size": 4}


class ActionHistoryObsCfg(ObservationTermCfg):
    """Configuration for action history."""
    func: callable = action_history
    params: dict = {"history_length": 4}


class CoverageRatioObsCfg(ObservationTermCfg):
    """Configuration for coverage ratio observation."""
    func: callable = coverage_ratio_obs
