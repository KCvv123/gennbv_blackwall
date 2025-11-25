"""Custom environment class for GenNBV with voxel grid and NBV-specific logic."""

import torch
import os
from collections import deque
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import SceneEntityCfg


class GenNBVEnv(ManagerBasedRLEnv):
    """GenNBV environment with voxel grid loading and coverage tracking.
    
    This extends the base ManagerBasedRLEnv with:
    - Ground truth voxel grid loading
    - Scanned voxel tracking
    - Camera image buffering
    - NBV-specific state management
    """
    
    cfg: ManagerBasedRLEnvCfg
    
    def __init__(self, cfg: ManagerBasedRLEnvCfg, render_mode: str | None = None, **kwargs):
        """Initialize GenNBV environment.
        
        Args:
            cfg: Environment configuration
            render_mode: Rendering mode (None for headless)
        """
        # Initialize parent
        super().__init__(cfg, render_mode, **kwargs)
        
        # Load voxel grid and initialize NBV-specific buffers
        self._init_nbv_buffers()
        
    def _init_nbv_buffers(self):
        """Initialize NBV-specific buffers for voxel tracking and coverage."""
        # Load actual voxel grid from file
        grid_path = os.path.join(
            os.path.dirname(__file__), 
            f"../../{self.cfg.voxel_grid_path}"
        )
        
        print(f"[GenNBVEnv] Loading voxel grid from: {grid_path}")
        grid_data = torch.load(grid_path, map_location=self.device)
        # Expected shape: [num_scenes, X, Y, Z, 4] = [256, 20, 20, 20, 4]
        
        num_scenes = grid_data.shape[0]
        grid_shape = grid_data.shape[1:4]  # [20, 20, 20]
        print(f"[GenNBVEnv] Loaded {num_scenes} scenes, voxel grid shape: {grid_shape}")
        
        # Assign scenes to environments
        # Cycle through scenes (循環分配)
        self.scene_ids = torch.arange(self.num_envs, device=self.device) % num_scenes
        
        # Load grids for all environments
        # grid_data is [num_scenes, 20, 20, 20, 4]
        # self.grid_gt becomes [num_envs, 20, 20, 20, 4]
        self.grid_gt = grid_data[self.scene_ids].to(self.device)
        
        # Calculate valid voxels per environment
        # Sum over spatial dims (1, 2, 3) -> [num_envs]
        self.num_valid_voxel_gt = self.grid_gt[..., 3].sum(dim=(1, 2, 3))
        
        # Extract voxel metadata
        # voxel_size: difference between adjacent voxel centers
        self.voxel_size_gt = torch.cat([
            grid_data[:, 1, 0, 0, 0:1] - grid_data[:, 0, 0, 0, 0:1],  # X
            grid_data[:, 0, 1, 0, 1:2] - grid_data[:, 0, 0, 0, 1:2],  # Y
            grid_data[:, 0, 0, 1, 2:3] - grid_data[:, 0, 0, 0, 2:3],  # Z
        ], dim=-1).to(self.device)  # [num_scenes, 3]
        
        # Grid spatial range (for coordinate conversion)
        x_range = grid_data[:, -1, 0, 0, 0:1] - grid_data[:, 0, 0, 0, 0:1]
        y_range = grid_data[:, 0, -1, 0, 1:2] - grid_data[:, 0, 0, 0, 1:2]
        z_range = grid_data[:, 0, 0, -1, 2:3] - grid_data[:, 0, 0, 0, 2:3]
        self.range_gt = torch.cat([
            x_range / 2, -x_range / 2,      # x_max, x_min
            y_range / 2, -y_range / 2,      # y_max, y_min
            z_range, torch.zeros_like(z_range)  # z_max, z_min
        ], dim=-1).to(self.device)  # [num_scenes, 6]
        
        print(f"[GenNBVEnv] Voxel size: {self.voxel_size_gt[0]}")
        print(f"[GenNBVEnv] Valid voxels: {self.num_valid_voxel_gt.item()}")
        
        # Initialize scanned voxel grid (tracks which voxels have been observed)
        self.scanned_gt_grid = torch.zeros_like(self.grid_gt)
        
        # Observation and action buffers for temporal stacking
        self.buffer_size = getattr(self.cfg, 'buffer_size', 4)
        
        # Buffer for depth images (if using visual observations)
        self.depth_buffer = deque(maxlen=self.buffer_size)
        for _ in range(self.buffer_size):
            # Initialize with zeros matching camera resolution
            self.depth_buffer.append(
                torch.zeros((self.num_envs, 240, 320), device=self.device)
            )
        
        # Buffer for actions (for observation)
        self.action_buffer = deque(maxlen=self.buffer_size)
        for _ in range(self.buffer_size):
            self.action_buffer.append(
                torch.zeros((self.num_envs, 5), device=self.device)  # 5D actions
            )
        
        # Coverage tracking buffer (for reward computation)
        self.reward_ratio_buf = deque(maxlen=max(self.buffer_size, 2))
        for _ in range(max(self.buffer_size, 2)):
            self.reward_ratio_buf.append(
                torch.zeros(self.num_envs, device=self.device)
            )
    
    def _reset_idx(self, env_ids: torch.Tensor | None):
        """Reset specified environments.
        
        Args:
            env_ids: Environment indices to reset
        """
        super()._reset_idx(env_ids)
        
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        
        # Reset scanned voxels for these environments
        # Note: In a multi-env setup, you'd need per-env voxel grids
        # For now, simplified implementation
        if len(env_ids) > 0:
            # Reset coverage tracking
            for buf in self.reward_ratio_buf:
                buf[env_ids] = 0.0
    
    def _get_observations(self) -> dict:
        """Compute observations including camera data.
        
        Returns:
            Dictionary of observations
        """
        # Get standard observations from parent
        obs = super()._get_observations()
        
        # Add camera observations if available
        if hasattr(self.scene, 'camera'):
            camera = self.scene.camera
            
            # Get depth image
            if camera.data.output is not None and "distance_to_image_plane" in camera.data.output:
                depth_image = camera.data.output["distance_to_image_plane"]
                
                # Update depth buffer
                self.depth_buffer.append(depth_image.clone())
                
                # Optionally add to observations
                # obs["depth"] = depth_image
        
        return obs
    
    def step(self, action: torch.Tensor):
        """Execute one time step within the environment.
        
        Args:
            action: Actions to execute
            
        Returns:
            Tuple of (observations, rewards, dones, truncated, info)
        """
        # Store action in buffer
        self.action_buffer.append(action.clone())
        
        # Execute parent step
        obs, rewards, terminated, truncated, info = super().step(action)
        
        # Update voxel coverage based on camera observations
        # TODO: Implement raycasting to update scanned_gt_grid
        # self._update_coverage()
        
        return obs, rewards, terminated, truncated, info
    
    def _update_coverage(self):
        """Update scanned voxel grid based on current camera view.
        
        This should perform raycasting from the camera to mark visible voxels.
        TODO: Implement using Warp or similar raycasting library.
        """
        pass
    
    def get_coverage_ratio(self) -> torch.Tensor:
        """Compute coverage ratio for each environment.
        
        Returns:
            Coverage ratio [0, 1] for each environment
        """
        # Sum over spatial dims (1, 2, 3) of the occupancy channel (index 3)
        # scanned_gt_grid: [num_envs, 20, 20, 20, 4]
        # result: [num_envs]
        layout_coverage = self.scanned_gt_grid[..., 3].sum(dim=(1, 2, 3)) / self.num_valid_voxel_gt
        return layout_coverage
