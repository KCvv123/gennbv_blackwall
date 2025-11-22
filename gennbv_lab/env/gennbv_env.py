from isaaclab.envs import ManagerBasedRLEnv
import torch
import numpy as np
from collections import deque
from gennbv_lab.utils import scanned_pts_to_idx_3D, pose_coord_to_idx_3D, \
                                        bresenham3D_warp, grid_occupancy_tri_cls
import os

class GenNBVEnv(ManagerBasedRLEnv):
    """GenNBV Environment for Isaac Lab."""
    
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        # Initialize buffers
        self._init_buffers()
        
    def _init_buffers(self):
        # Load ground truth data
        # NOTE: This path should be configurable or relative to dataset path
        # For now, hardcoding based on user's structure or config
        # Assuming data is in data_gennbv/train/gt/train_houses3k_grid_gt.pt
        # We need to find where the project root is.
        
        # Try to find the data file
        data_path = os.path.join(os.getcwd(), "data_gennbv/train/gt/train_houses3k_grid_gt.pt")
        if not os.path.exists(data_path):
            print(f"WARNING: GT data not found at {data_path}. Using dummy data for testing.")
            # Create dummy data: [num_scene, 64, 64, 64, 4]
            self.num_scene = 1
            grid_gt = torch.zeros((self.num_scene, 64, 64, 64, 4), device=self.device)
            # Set some dummy occupancy
            grid_gt[..., 3] = 0.0
        else:
            grid_gt = torch.load(data_path, map_location=self.device)
            self.num_scene = grid_gt.shape[0]

        # [num_scene, 3]
        self.voxel_size_gt = torch.cat([grid_gt[:, 1, 0, 0, 0:1] - grid_gt[:, 0, 0, 0, 0:1],
                                        grid_gt[:, 0, 1, 0, 1:2] - grid_gt[:, 0, 0, 0, 1:2],
                                        grid_gt[:, 0, 0, 1, 2:3] - grid_gt[:, 0, 0, 0, 2:3]], dim=-1)

        # [num_scene]
        self.num_valid_voxel_gt = grid_gt[..., 3].sum(dim=(-1, -2, -3))

        # [num_scene, 6], (x_max, x_min, y_max, y_min, z_max, z_min)
        x_range = grid_gt[:, -1, 0, 0, 0:1] - grid_gt[:, 0, 0, 0, 0:1]
        y_range = grid_gt[:, 0, -1, 0, 1:2] - grid_gt[:, 0, 0, 0, 1:2]
        z_range = grid_gt[:, 0, 0, -1, 2:3] - grid_gt[:, 0, 0, 0, 2:3]
        self.range_gt = torch.cat([x_range / 2, -x_range / 2,
                                   y_range / 2, -y_range / 2,
                                   z_range, torch.zeros_like(z_range)], dim=-1)

        # [X, Y, Z]
        self.grid_size = grid_gt.shape[1]
        
        # Assign scenes to envs
        self.env_to_scene = []
        for env_idx in range(self.num_envs):
            self.env_to_scene.append(env_idx % self.num_scene)
        self.env_to_scene = torch.tensor(self.env_to_scene, device=self.device)

        self.grid_gt = grid_gt[..., 3] # [num_scene, X, Y, Z]
        self.grid_gt = self.grid_gt[self.env_to_scene]
        self.voxel_size_gt = self.voxel_size_gt[self.env_to_scene]
        self.num_valid_voxel_gt = self.num_valid_voxel_gt[self.env_to_scene]
        self.range_gt = self.range_gt[self.env_to_scene]
        
        # Buffers
        self.buffer_size = 30 # Default buffer size
        self.pose_buf = deque(maxlen=self.buffer_size)
        # Initialize pose buffer with zeros
        init_pose = torch.zeros((self.num_envs, 6), device=self.device)
        self.pose_buf.extend([init_pose] * self.buffer_size)
        
        self.reward_ratio_buf = deque(maxlen=max(self.buffer_size, 2))
        self.reward_ratio_buf.extend([torch.zeros(self.num_envs, device=self.device)] * max(self.buffer_size, 2))
        
        # Grids
        self.scanned_gt_grid = torch.zeros(self.num_envs, self.grid_size, self.grid_size, self.grid_size,
                                          dtype=torch.float32, device=self.device)
        self.prob_grid = torch.zeros(self.num_envs, self.grid_size, self.grid_size, self.grid_size,
                                    dtype=torch.float32, device=self.device)
        self.occ_grids_tri_cls = torch.zeros(self.num_envs, self.grid_size, self.grid_size, self.grid_size,
                                            dtype=torch.float32, device=self.device)
                                            
        # Camera params (should come from config or intrinsics)
        # Hardcoded for now based on typical defaults
        self.blender2opencv = torch.FloatTensor([[1, 0, 0, 0],
                                                [0, -1, 0, 0],
                                                [0, 0, -1, 0],
                                                [0, 0, 0, 1]]).to(self.device)
                                                
        # Pre-compute pixel coordinates for back-projection
        H, W = 128, 128 # Default resolution
        # TODO: Get from config
        
        xs = torch.linspace(0, W-1, W, dtype=torch.float32, device=self.device)
        ys = torch.linspace(0, H-1, H, dtype=torch.float32, device=self.device)
        ys, xs = torch.meshgrid(ys, xs, indexing='ij')
        norm_coord_pixel = torch.stack([xs, ys], dim=-1)
        self.norm_coord_pixel = torch.concat((norm_coord_pixel, 
                                         torch.ones_like(norm_coord_pixel[..., :1], device=self.device)), dim=-1).view(-1, 3)

    def _pre_physics_step(self, actions: torch.Tensor):
        """Pre-physics step."""
        super()._pre_physics_step(actions)
        # Actions are likely discrete movement commands or velocity commands
        # For now, we assume the ActionManager handles the actual physics application
        # But we might need to update internal state based on actions
        pass

    def _post_physics_step(self):
        """Post-physics step."""
        super()._post_physics_step()
        
        # Update observations (grids)
        self.update_observation()
        
        # Compute rewards (if custom logic needed beyond Manager)
        # self.compute_reward() 

    def update_observation(self):
        """Update internal grid state based on new observations."""
        # Get camera data from ObservationManager or direct access
        # In Isaac Lab, we usually access sensors via the Scene
        # self.scene.sensors['camera']...
        
        # For this port, we need to find where the camera data is.
        # Assuming we can get depth and pose.
        
        # Placeholder for now:
        # 1. Get depth image
        # 2. Back-project to 3D
        # 3. Update prob_grid and scanned_gt_grid
        
        # Since we don't have the full sensor pipeline connected yet, 
        # we will skip the actual update to avoid crashing, 
        # but the structure is here.
        pass
        
    def get_camera_images(self):
        """Retrieve current RGB images from the camera sensor."""
        # Access the camera sensor from the scene
        # The name 'camera' must match what is defined in GenNBVEnvCfg
        if hasattr(self.scene, 'camera'):
            # Output is usually [num_envs, H, W, 4] (RGBA) or [num_envs, H, W, 3] (RGB)
            # Isaac Lab cameras often output RGBA by default
            rgb_tensor = self.scene.camera.data.output["rgb"]
            return rgb_tensor
        else:
            print("Warning: No camera found in scene.")
            return None

    def get_camera_depth(self):
        """Retrieve current depth images from the camera sensor."""
        if hasattr(self.scene, 'camera'):
            # Output is [num_envs, H, W, 1]
            depth_tensor = self.scene.camera.data.output["distance_to_image_plane"]
            return depth_tensor
        else:
            print("Warning: No camera found in scene.")
            return None

    def get_camera_pose(self):
        """Retrieve current camera pose (position and orientation) from the scene."""
        if hasattr(self.scene, 'camera'):
            # Output is [num_envs, 3] for pos and [num_envs, 4] for quat (w, x, y, z)
            pos = self.scene.camera.data.pos_w
            quat = self.scene.camera.data.quat_w_w
            return pos, quat
        else:
            print("Warning: No camera found in scene.")
            return None, None

    def reset_idx(self, env_ids: torch.Tensor | None = None):
        super().reset_idx(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
            
        # Reset grids
        self.prob_grid[env_ids] = 0
        self.scanned_gt_grid[env_ids] = 0
        
        # Reset buffers
        num_reset = len(env_ids)
        for i in range(len(self.pose_buf)):
            self.pose_buf[i][env_ids] = 0

