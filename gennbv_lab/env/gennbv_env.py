"""Custom environment class for GenNBV with voxel grid and NBV-specific logic."""

import torch
import os
from collections import deque
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import SceneEntityCfg, ObservationManager, RewardManager, TerminationManager, EventManager
from isaaclab.scene import InteractiveScene

from gennbv_lab.backproject import depth_to_pointcloud
from gennbv_lab.utils import scanned_pts_to_idx_3D, bresenham3D_pycuda, bresenham3D_warp, pose_coord_to_idx_3D, PYCUDA_AVAILABLE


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
        
        # Manually spawn houses for each environment
        # This is necessary because each environment needs a DIFFERENT house asset (different URDF)
        # Standard Isaac Lab InteractiveScene spawns the SAME asset for all envs
        self._spawn_houses()
        
        # Load voxel grid and initialize NBV-specific buffers
        self._init_nbv_buffers()

    def _spawn_houses(self):
        """Spawn different house assets for each environment based on scene ID."""
        import isaaclab.sim as sim_utils
        from gennbv_lab.utils import get_all_urdf_paths
        
        # Get all URDF paths
        urdf_dir = self.cfg.scene_urdf_dir
        # Resolve absolute path if needed
        if not os.path.isabs(urdf_dir):
            urdf_dir = os.path.join(os.path.dirname(__file__), f"../../{urdf_dir}")
            
        urdf_files = get_all_urdf_paths(urdf_dir)
        if not urdf_files:
            print(f"[Error] No URDF files found in {urdf_dir}")
            return

        print(f"[GenNBVEnv] Found {len(urdf_files)} URDF files. Spawning houses...")
        
        # Calculate scene IDs for each env (same as in _init_nbv_buffers)
        num_scenes = len(urdf_files)
        
        # Iterate through all environments and spawn the corresponding house
        for i in range(self.num_envs):
            # Apply offset for batch training
            scene_id = (i + self.cfg.scene_offset) % num_scenes
            urdf_path = urdf_files[scene_id]
            
            # Define prim path for this environment's house
            # Note: self.scene.env_origins contains the global origin of each env
            prim_path = f"/World/envs/env_{i}/House"
            
            # Create spawn configuration
            spawn_cfg = sim_utils.UrdfFileCfg(
                asset_path=urdf_path,
                fix_base=True,
                joint_drive=None,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=False),
            )
            
            # Spawn the asset
            # We use the env_origins from the scene to place it correctly
            # Actually, since we are spawning UNDER /World/envs/env_{i}, 
            # and env_{i} is already transformed by the Cloner, 
            # we should spawn at (0,0,0) LOCAL to env_{i}.
            spawn_cfg.func(prim_path, spawn_cfg)
            
        print(f"[GenNBVEnv] Successfully spawned {self.num_envs} houses.")
        # Store scene names for logging
        self.scene_names = [os.path.basename(f) for f in urdf_files]
        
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
        # Apply scene_offset from config
        scene_offset = getattr(self.cfg, 'scene_offset', 0)
        self.scene_ids = (torch.arange(self.num_envs, device=self.device) + scene_offset) % num_scenes
        
        # Load grids for all environments
        # grid_data is [num_scenes, 20, 20, 20, 4]
        # self.grid_gt becomes [num_envs, 20, 20, 20, 4]
        self.grid_gt = grid_data[self.scene_ids].to(self.device)
        
        # Calculate valid voxels per environment
        # Sum over spatial dims (1, 2, 3) -> [num_envs]
        self.num_valid_voxel_gt = self.grid_gt[..., 3].sum(dim=(1, 2, 3))
        
        # Extract voxel metadata
        # voxel_size: difference between adjacent voxel centers
        voxel_size_all = torch.cat([
            grid_data[:, 1, 0, 0, 0:1] - grid_data[:, 0, 0, 0, 0:1],  # X
            grid_data[:, 0, 1, 0, 1:2] - grid_data[:, 0, 0, 0, 1:2],  # Y
            grid_data[:, 0, 0, 1, 2:3] - grid_data[:, 0, 0, 0, 2:3],  # Z
        ], dim=-1).to(self.device)  # [num_scenes, 3]
        self.voxel_size_gt = voxel_size_all[self.scene_ids] # [num_envs, 3]
        
        # Grid spatial range (for coordinate conversion)
        x_range = grid_data[:, -1, 0, 0, 0:1] - grid_data[:, 0, 0, 0, 0:1]
        y_range = grid_data[:, 0, -1, 0, 1:2] - grid_data[:, 0, 0, 0, 1:2]
        z_range = grid_data[:, 0, 0, -1, 2:3] - grid_data[:, 0, 0, 0, 2:3]
        range_all = torch.cat([
            x_range / 2, -x_range / 2,      # x_max, x_min
            y_range / 2, -y_range / 2,      # y_max, y_min
            z_range, torch.zeros_like(z_range)  # z_max, z_min
        ], dim=-1).to(self.device)  # [num_scenes, 6]
        self.range_gt = range_all[self.scene_ids] # [num_envs, 6]
        
        print(f"[GenNBVEnv] Voxel size: {self.voxel_size_gt[0]}")
        print(f"[GenNBVEnv] Valid voxels (mean): {self.num_valid_voxel_gt.float().mean().item():.1f}")
        
        # Initialize scanned voxel grid (tracks which voxels have been observed)
        self.scanned_gt_grid = torch.zeros_like(self.grid_gt)
        
        # Observation and action buffers for temporal stacking
        self.buffer_size = getattr(self.cfg, 'buffer_size', 4)
        
        # Buffer for depth images (if using visual observations)
        self.depth_buffer = deque(maxlen=self.buffer_size)
        for _ in range(self.buffer_size):
            # Initialize with zeros matching camera resolution (64x64)
            self.depth_buffer.append(
                torch.zeros((self.num_envs, 64, 64), device=self.device)
            )
            
        # Buffer for grayscale images (for original GenNBV observation)
        self.grayscale_buffer = deque(maxlen=self.buffer_size)
        for _ in range(self.buffer_size):
            # Initialize with zeros matching camera resolution (64x64)
            self.grayscale_buffer.append(
                torch.zeros((self.num_envs, 1, 64, 64), device=self.device)
            )
        
        # Buffer for actions (for observation)
        self.action_history_buffer = deque(maxlen=self.buffer_size)
        for _ in range(self.buffer_size):
            self.action_history_buffer.append(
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
            
            # Reset scanned grid for these environments
            self.scanned_gt_grid[env_ids] = 0
    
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
                
            # Get RGB image and convert to grayscale
            if camera.data.output is not None and "rgb" in camera.data.output:
                rgb_image = camera.data.output["rgb"] # [num_envs, H, W, 4]
                # Convert to grayscale: 0.2989 * R + 0.5870 * G + 0.1140 * B
                # rgb_image[..., :3] is [num_envs, H, W, 3]
                # We want [num_envs, 1, H, W]
                rgb_permuted = rgb_image[..., :3].permute(0, 3, 1, 2).float()
                r, g, b = rgb_permuted[:, 0:1], rgb_permuted[:, 1:2], rgb_permuted[:, 2:3]
                grayscale = 0.2989 * r + 0.5870 * g + 0.1140 * b
                
                # Update grayscale buffer
                self.grayscale_buffer.append(grayscale.clone())
        
        return obs
    
    def step(self, action: torch.Tensor):
        """Execute one time step within the environment.
        
        Args:
            action: Actions to execute
            
        Returns:
            Tuple of (observations, rewards, dones, truncated, info)
        """
        # Store action in buffer
        self.action_history_buffer.append(action.clone())
        
        # Execute parent step
        obs, rewards, terminated, truncated, info = super().step(action)
        
        # Update voxel coverage based on camera observations
        # Implement raycasting to update scanned_gt_grid
        self._update_coverage()
        
        # Add per-environment metrics to info for logging
        # These are tensors of shape [num_envs]
        info["log"] = {
            "scene_id": self.scene_ids,
            "valid_voxels": self.num_valid_voxel_gt,
            "current_coverage": self.get_coverage_ratio(),
        }
        
        return obs, rewards, terminated, truncated, info
    
    def _update_coverage(self):
        """Update scanned voxel grid based on current camera view.
        
        Performs raycasting from camera to observed points to mark voxels as free/occupied.
        """
        # Get camera data
        # Depth: (num_envs, H, W)
        # Access camera via sensors dictionary since direct attribute access failed
        camera = self.scene.sensors["camera"]
        depth = camera.data.output["distance_to_image_plane"]
        if depth.dim() == 4 and depth.shape[-1] == 1:
            depth = depth.squeeze(-1)
        
        # Intrinsics: (num_envs, 3, 3)
        intrinsics = camera.data.intrinsic_matrices
        
        # Camera Pose: (num_envs, 3) pos, (num_envs, 4) quat
        # We need 4x4 matrices for backprojection
        
        # Construct pose matrices
        pos = camera.data.pos_w
        quat = camera.data.quat_w_world if hasattr(camera.data, "quat_w_world") else camera.data.quat_w
        
        # Convert quat to rotation matrix
        # Using pytorch3d or similar if available, or manual implementation
        # Isaac Lab uses (w, x, y, z) convention
        
        # Simple quat to rot matrix
        b, c, d, a = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3] # w, x, y, z
        
        # R = [1-2y^2-2z^2, 2xy-2zw, 2xz+2yw]
        #     [2xy+2zw, 1-2x^2-2z^2, 2yz-2xw]
        #     [2xz-2yw, 2yz+2xw, 1-2x^2-2y^2]
        
        # Wait, standard formula for (w, x, y, z) is:
        # R = [1-2(y^2+z^2)  2(xy-zw)      2(xz+yw)]
        #     [2(xy+zw)      1-2(x^2+z^2)  2(yz-xw)]
        #     [2(xz-yw)      2(yz+xw)      1-2(x^2+y^2)]
        
        # Let's use a helper if possible, but manual is fine for batch
        # w=b, x=c, y=d, z=a
        
        # Actually, let's use math_utils from Isaac Lab if available, but to be safe/fast:
        # Re-map to x, y, z, w for standard formulas if needed, but here:
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        
        xx = x * x
        yy = y * y
        zz = z * z
        xy = x * y
        xz = x * z
        yz = y * z
        xw = x * w
        yw = y * w
        zw = z * w
        
        rot_mat = torch.stack([
            1 - 2 * (yy + zz), 2 * (xy - zw), 2 * (xz + yw),
            2 * (xy + zw), 1 - 2 * (xx + zz), 2 * (yz - xw),
            2 * (xz - yw), 2 * (yz + xw), 1 - 2 * (xx + yy)
        ], dim=-1).reshape(-1, 3, 3)
        
        # Construct 4x4 pose matrices
        poses = torch.eye(4, device=self.device).unsqueeze(0).repeat(self.num_envs, 1, 1)
        poses[:, :3, :3] = rot_mat
        poses[:, :3, 3] = pos
        
        # 1. Backproject depth to 3D points
        # points_world: (num_envs, H*W, 3)
        points_world = depth_to_pointcloud(depth, intrinsics, poses, device=self.device)
        
        # 2. Convert points to voxel indices
        # pts_target_idxs: list of (num_valid_pts, 3) tensors
        pts_target_idxs = scanned_pts_to_idx_3D(
            list(points_world), # Expects list of tensors
            self.range_gt,
            self.voxel_size_gt,
            map_size=20 # Grid size is 20x20x20
        )
        
        # 3. Convert camera positions to voxel indices (source points)
        # poses_idx: (num_envs, 3)
        pts_source_idx = pose_coord_to_idx_3D(
            pos,
            self.range_gt,
            self.voxel_size_gt,
            map_size=20
        )
        
        # 4. Raycasting
        # We need to process each environment
        # bresenham3D_pycuda expects batched source and target, but target is a list of variable length
        # We might need to loop or batch carefully.
        # The original code likely looped or flattened.
        # scanned_pts_to_idx_3D returns a list.
        
        for i in range(self.num_envs):
            target_pts = pts_target_idxs[i]
            if len(target_pts) == 0:
                continue
                
            source_pt = pts_source_idx[i].unsqueeze(0) # (1, 3)
            
            # Raycasting
            # trajectory_pts: (num_rays * max_pts, 3)
            if PYCUDA_AVAILABLE:
                trajectory_pts = bresenham3D_pycuda(source_pt, target_pts, map_size=20)
            else:
                trajectory_pts = bresenham3D_warp(source_pt, target_pts, map_size=20)
                
            # 5. Update grid
            # Mark visited voxels as free (0) or occupied (1)
            # Actually, GenNBV logic:
            # - Ray trace marks free space
            # - End points mark occupied space (if within range)
            # But scanned_gt_grid tracks *observed* voxels.
            # Usually:
            # - scanned_gt_grid[..., 3] = 1 (observed)
            # - scanned_gt_grid[..., 0-2] = coordinates?
            # Or scanned_gt_grid stores the *ground truth* values of observed voxels?
            
            # Original logic:
            # self.scanned_gt_grid[env_idx, traj_x, traj_y, traj_z] = self.grid_gt[env_idx, traj_x, traj_y, traj_z]
            
            if len(trajectory_pts) > 0:
                # Clamp indices to be safe
                traj_x = torch.clamp(trajectory_pts[:, 0], 0, 19)
                traj_y = torch.clamp(trajectory_pts[:, 1], 0, 19)
                traj_z = torch.clamp(trajectory_pts[:, 2], 0, 19)
                
                # Update scanned grid with ground truth values
                self.scanned_gt_grid[i, traj_x, traj_y, traj_z] = self.grid_gt[i, traj_x, traj_y, traj_z]
    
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

    def get_coverage_count(self) -> torch.Tensor:
        """Compute raw coverage count for each environment.
        
        Returns:
            Number of covered voxels for each environment
        """
        # Sum over spatial dims (1, 2, 3) of the occupancy channel (index 3)
        return self.scanned_gt_grid[..., 3].sum(dim=(1, 2, 3))
