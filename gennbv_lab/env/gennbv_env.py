"""Custom environment class for GenNBV with voxel grid and NBV-specific logic."""

import torch
import os
import numpy as np
import gymnasium as gym
from collections import deque
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import SceneEntityCfg, ObservationManager, RewardManager, TerminationManager, EventManager
from isaaclab.scene import InteractiveScene
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, quat_apply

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
        # For single-env debugging, anchor env origins at zero to align voxel grid and spawned assets.
        if self.num_envs == 1:
            self.scene.env_origins[:] = 0.0
        # Track whether to apply reset look-at and a global step counter for scheduled disable
        self.use_reset_lookat = bool(getattr(cfg, "use_reset_lookat", True))
        self.lookat_disable_step = int(getattr(cfg, "lookat_disable_step", 0))
        self.global_step_count = 0
        
        # Override action space with explicit bounds for DroneTeleportAction
        # This matches the "Dense Discrete" index ranges from the original GenNBV paper.
        # Indices: [x, y, z, yaw, pitch, roll]
        # Ranges: x:0-80, y:0-80, z:0-50, yaw:0-0, pitch:0-12, roll:0-12
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([80.0, 80.0, 50.0, 0.0, 12.0, 12.0], dtype=np.float32),
            dtype=np.float32
        )
        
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
        from pxr import UsdGeom
        import omni.usd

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
            spawn_cfg.func(prim_path, spawn_cfg)

        print(f"[GenNBVEnv] Successfully spawned {self.num_envs} houses.")
        # Store scene names for logging
        self.scene_names = [os.path.basename(f) for f in urdf_files]
        # Debug: read house transform for env0 and recenter if needed
        try:
            stage = omni.usd.get_context().get_stage()
            prim = stage.GetPrimAtPath("/World/envs/env_0/House")
            if prim.IsValid():
                xform = UsdGeom.Xformable(prim)
                tf = xform.ComputeLocalToWorldTransform(0)
                pos = tf.ExtractTranslation()
                quat = tf.ExtractRotationQuat()
                print(f"[DEBUG] House env0 pose: pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
                      f"quat=({quat.real:.3f},{quat.imaginary[0]:.3f},{quat.imaginary[1]:.3f},{quat.imaginary[2]:.3f})")
                # If far from origin, apply a translate op to recenter
                if abs(pos[0]) > 0.5 or abs(pos[1]) > 0.5:
                    translate_op = xform.AddTranslateOp()
                    translate_op.Set((0.0, 0.0, pos[2]))
                    print(f"[INFO] Recentred House env0 to (0,0,{pos[2]:.3f})")
        except Exception as e:
            print(f"[WARN] Failed to read/recenter house pose: {e}")
        # Debug: read house transform for env0
        try:
            stage: Usd.Stage = UsdGeom.GetStage()
            prim = stage.GetPrimAtPath("/World/envs/env_0/House")
            if prim.IsValid():
                xform = UsdGeom.Xformable(prim)
                tf = xform.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetOrthonormalized()
                pos = tf.ExtractTranslation()
                quat = tf.ExtractRotationQuat()
                print(f"[DEBUG] House env0 pose: pos={pos} quat={(quat.real, quat.imaginary[0], quat.imaginary[1], quat.imaginary[2])}")
        except Exception as e:
            print(f"[WARN] Failed to read house pose: {e}")
        
    def _init_nbv_buffers(self):
        """Initialize NBV-specific buffers for voxel tracking and coverage."""
        print("[DEBUG] _init_nbv_buffers start")
        # Cache sensor range used for depth clamping and default spawn posture
        self.max_depth_distance = getattr(self.cfg, "max_depth_distance", 20.0)
        init_action = getattr(self.cfg, "init_action_idx", (40.0, 40.0, 50.0, 0.0, 12.0, 0.0))
        self.init_action_idx = torch.tensor(init_action, dtype=torch.float32, device=self.device)
        init_pose = getattr(self.cfg, "init_pose_buf", (0.0, 0.0, 10.1, 0.0, 0.5 * np.pi, 0.0))
        self.init_pose_offset = torch.tensor(init_pose, dtype=torch.float32, device=self.device)

        # Load actual voxel grid from file
        # Path is relative to project root /workspace/GenNBV
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        grid_path = os.path.join(project_root, self.cfg.voxel_grid_path)
        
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
        ], dim=-1).abs().to(self.device)  # [num_scenes, 3], ensure positive spacing
        self.voxel_size_gt = voxel_size_all[self.scene_ids] # [num_envs, 3]
        
        # Grid spatial range (for coordinate conversion)
        range_min = grid_data[:, 0, 0, 0, :3].to(self.device)
        range_max = grid_data[:, -1, -1, -1, :3].to(self.device)
        # Some datasets store the axes in descending order, so enforce proper min/max ordering.
        xyz_min = torch.minimum(range_min, range_max)
        xyz_max = torch.maximum(range_min, range_max)
        range_gt_all = torch.cat([xyz_min, xyz_max], dim=-1) # [num_scenes, 6] as (min, max)
        self.range_gt = range_gt_all[self.scene_ids] # [num_envs, 6]
        
        print(f"[GenNBVEnv] Voxel size: {self.voxel_size_gt[0]}")
        print(f"[GenNBVEnv] Valid voxels (mean): {self.num_valid_voxel_gt.float().mean().item():.1f}")
        
        # Initialize scanned voxel grid (tracks which voxels have been observed)
        self.scanned_gt_grid = torch.zeros(self.num_envs, *grid_shape, 4, device=self.device)
        
        # prob_grid: Probabilistic Occupancy Grid (Estimated Map)
        # Initialized to 0 (Unknown)
        self.prob_grid = torch.zeros(self.num_envs, *grid_shape, device=self.device)
        
        # occ_grids_tri_cls: Tri-state Grid {-1: Free, 0: Unknown, 1: Occupied}
        # Initialized to 0
        self.occ_grids_tri_cls = torch.zeros(self.num_envs, *grid_shape, device=self.device)
        
        # Observation and action buffers for temporal stacking
        self.buffer_size = getattr(self.cfg, 'buffer_size', 4)
        
        # Buffer for depth images (if using visual observations)
        self.depth_buffer = deque(maxlen=self.cfg.buffer_size)
        for _ in range(self.cfg.buffer_size):
            self.depth_buffer.append(
                torch.zeros((self.num_envs, 64, 64), device=self.device)
            )
            
        # Buffer for grayscale images (for original GenNBV observation)
        self.grayscale_buffer = deque(maxlen=self.cfg.buffer_size)
        for _ in range(self.cfg.buffer_size):
            # Initialize with zeros matching camera resolution (64x64)
            self.grayscale_buffer.append(
                torch.zeros((self.num_envs, 1, 64, 64), device=self.device)
            )
        
        # Buffer for actions (for observation)
        self.action_history_buffer = deque(maxlen=self.cfg.buffer_size)
        for _ in range(self.cfg.buffer_size):
            self.action_history_buffer.append(
                torch.zeros((self.num_envs, 6), device=self.device)  # 6D actions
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
        print(f"[DEBUG] _reset_idx called for {len(env_ids) if env_ids is not None else 'all'} envs")
        super()._reset_idx(env_ids)
        print(f"[DEBUG] super()._reset_idx completed")
        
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
            self.prob_grid[env_ids] = 0
            self.occ_grids_tri_cls[env_ids] = 0

            # Reposition drone near scene center to ensure camera views geometry
            drone = None
            if "drone" in self.scene.articulations:
                drone = self.scene.articulations["drone"]
            elif hasattr(self.scene, "rigid_objects") and "drone" in self.scene.rigid_objects:
                drone = self.scene.rigid_objects["drone"]
            elif "drone" in self.scene:
                drone = self.scene["drone"]

            if drone is not None:
                env_ids_t = env_ids if isinstance(env_ids, torch.Tensor) else torch.tensor(env_ids, device=self.device)
                print(f"[DEBUG] Resetting drone pose for env_ids={env_ids_t.tolist()}, env_origin0={self.scene.env_origins[0].tolist()}")
                range_min = self.range_gt[:, 0:3]
                range_max = self.range_gt[:, 3:6]
                center_local = 0.5 * (range_min + range_max)
                center_world = center_local + self.scene.env_origins
                pos_offset = torch.tensor([0.0, 0.0, 0.5], device=self.device)  # closer to voxel center
                if env_ids_t.numel() > 0 and env_ids_t[0] == 0:
                    print(f"[DEBUG] center_world env0={center_world[0].tolist()}, env_origin0={self.scene.env_origins[0].tolist()}, pos_offset={pos_offset.tolist()}")
                # Start from current sim root_state to ensure correct schema
                root_pose = drone.data.root_state_w.clone()
                root_pose[:, :3] = center_world + pos_offset
                # Orientation from init pose buffer
                roll, pitch, yaw = self.init_pose_offset[3:]
                roll_tensor = torch.full((self.num_envs,), roll.item(), device=self.device)
                pitch_tensor = torch.full((self.num_envs,), pitch.item(), device=self.device)
                yaw_tensor = torch.full((self.num_envs,), yaw.item(), device=self.device)
                quat = quat_from_euler_xyz(roll_tensor, pitch_tensor, yaw_tensor)
                root_pose[:, 3:7] = quat
                drone.write_root_pose_to_sim(root_pose[:, :7], env_ids=env_ids_t)
                # force sim update and log pose
                self.sim.forward()
                current_pose = drone.data.root_state_w[:, :7]
                print(f"[DEBUG] Drone pose after write (env0): {current_pose[0].tolist()}")

                # Force camera world pose to follow drone + offset
                camera = self.scene.sensors.get("camera", None)
                if camera is not None:
                    cam_offset_pos = torch.tensor([0.0, 0.0, 0.2], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
                    cam_pos_w = drone.data.root_pos_w + cam_offset_pos  # keep offset in world z
                    if self.use_reset_lookat:
                        # Aim at voxel center on reset to ensure initial visibility
                        center_world = center_local + self.scene.env_origins
                        camera.set_world_poses_from_view(eyes=cam_pos_w, targets=center_world)
                        print(f"[DEBUG] camera follow drone pos={cam_pos_w[0].tolist()} center={center_world[0].tolist()}")
                    else:
                        # Keep camera looking straight down (no forced target); helps avoid sudden re-aim
                        down_dir = torch.tensor([0.0, 0.0, -1.0], device=self.device).unsqueeze(0).expand(self.num_envs, -1)
                        camera.set_world_poses_from_view(eyes=cam_pos_w, targets=cam_pos_w + down_dir)
                        print(f"[DEBUG] camera follow drone pos={cam_pos_w[0].tolist()} without look-at assist")
            else:
                print("[WARN] Drone asset not found in scene; skipping pose reset.")
    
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

        # Update global step count and optionally disable reset look-at after threshold
        self.global_step_count += 1
        if (
            self.use_reset_lookat
            and self.lookat_disable_step > 0
            and self.global_step_count >= self.lookat_disable_step
        ):
            self.use_reset_lookat = False
            print(f"[INFO] Auto-disabled reset look-at at step {self.global_step_count} (threshold={self.lookat_disable_step})")
        
        return obs, rewards, terminated, truncated, info
    
    def _update_coverage(self):
        """Update coverage and probabilistic grid using raycasting."""
        camera_sensor = self.scene.sensors.get("camera", None)
        if camera_sensor is None:
            print("[WARN] Camera sensor not found, skipping coverage update.")
            return
        try:
            camera_outputs = camera_sensor.data.output
        except RuntimeError as err:
            print(f"[WARN] Camera sensor output not ready ({err}), skipping coverage update.")
            return
        if camera_outputs is None:
            print("[WARN] Camera sensor output empty, skipping coverage update.")
            return
        if "distance_to_image_plane" not in camera_outputs:
            print("[WARN] Camera distance buffer missing, skipping coverage update.")
            return

        depth = camera_outputs["distance_to_image_plane"]
        if self.common_step_counter == 0:
            print(f"[DEBUG] Raw depth min/max (pre-clamp): {depth.min().item():.4f}/{depth.max().item():.4f}")
        if depth.numel() == 0:
            print("[WARN] Camera depth buffer empty, skipping coverage update.")
            return

        depth = depth.squeeze(-1) # [num_envs, H, W]
        # Replace invalid values with a finite max range to keep rays useful
        max_depth = getattr(self, "max_depth_distance", 50.0)
        depth = torch.nan_to_num(depth, nan=0.0, posinf=max_depth, neginf=0.0)
        depth = torch.clamp(depth, min=0.0, max=max_depth)
        
        # Grid size derived from loaded voxel grid
        grid_size = int(self.grid_gt.shape[1])
        
        # Get Camera Pose
        camera_pos_w = self.scene.sensors["camera"].data.pos_w
        camera_quat_w = self.scene.sensors["camera"].data.quat_w_world
        if self.common_step_counter == 0:
            print(f"[DEBUG] cam_pos_w[0]={camera_pos_w[0].tolist()}, cam_quat_w[0]={camera_quat_w[0].tolist()}")
        
        # Import utils locally to avoid circular imports
        from gennbv_lab.utils import backproject_depth_to_world, scanned_pts_to_idx_3D, pose_coord_to_idx_3D, bresenham3D_pycuda, grid_occupancy_tri_cls
        
        # 1. Backproject Depth to 3D Points (World Frame)
        # [num_envs, H, W, 3]
        intrinsics = getattr(self.scene.sensors["camera"].data, "intrinsic_matrices", None)
        points_w = backproject_depth_to_world(depth, camera_pos_w, camera_quat_w, intrinsics=intrinsics)
        
        # Flatten points
        points_w_flat = points_w.reshape(self.num_envs, -1, 3)
        
        # 2. Map to Voxel Indices (Target Points)
        # Transform to Local Frame (relative to env origin)
        points_l = points_w_flat
        
        # Convert to list of tensors for utils
        # utils.scanned_pts_to_idx_3D expects list of [N, 3] tensors
        points_l_list = [p for p in points_l]
        
        pts_idx_all = scanned_pts_to_idx_3D(
            points_l_list,
            self.range_gt,
            self.voxel_size_gt,
            map_size=grid_size
        )
        
        # 3. Map Camera Pose to Voxel Indices (Source Points)
        # Camera position in local frame
        camera_pos_l = camera_pos_w - self.scene.env_origins
        
        pose_idx_3D = pose_coord_to_idx_3D(
            camera_pos_l,
            self.range_gt,
            self.voxel_size_gt,
            map_size=grid_size
        )
        
        # Early debug: print voxel bounds and in-bounds counts on first steps
        if self.common_step_counter < 3:
            xyz_min = self.range_gt[:, 0:3] - 0.5 * self.voxel_size_gt
            xyz_max = self.range_gt[:, 3:6] + 0.5 * self.voxel_size_gt
            if intrinsics is not None:
                print(f"[DEBUG Coverage] intrinsics[0]={intrinsics[0].tolist()}")
            print(f"[DEBUG Coverage] grid_size={grid_size}, range_gt[0]={self.range_gt[0].tolist()}, "
                  f"voxel_size_gt[0]={self.voxel_size_gt[0].tolist()}")
            print(f"[DEBUG Coverage] camera prim={self.scene.sensors['camera'].cfg.prim_path}")
            for env_i in range(min(2, self.num_envs)):
                pts_env = points_l_list[env_i]
                bound_mask = ((pts_env > xyz_min[env_i]) & (pts_env < xyz_max[env_i])).all(dim=-1)
                in_bounds = int(bound_mask.sum().item())
                pts_min = pts_env.amin(dim=0).tolist()
                pts_max = pts_env.amax(dim=0).tolist()
                print(f"[DEBUG Coverage] Env {env_i} camera_pos_w={camera_pos_w[env_i].tolist()} quat={camera_quat_w[env_i].tolist()}")
                tgt = pts_idx_all[env_i]
                tgt_count = tgt.shape[0] if hasattr(tgt, "shape") else 0
                tgt_min = tgt.min(dim=0).values.tolist() if tgt_count > 0 else None
                tgt_max = tgt.max(dim=0).values.tolist() if tgt_count > 0 else None
                pose_idx = pose_idx_3D[env_i].tolist()
                pose_oob = bool((pose_idx_3D[env_i] < 0).any() or (pose_idx_3D[env_i] >= grid_size).any())
                print(f"[DEBUG Coverage] Env {env_i}: pts_min={pts_min}, pts_max={pts_max}, "
                      f"in_bounds_pts={in_bounds}/{pts_env.shape[0]}, "
                      f"targets={tgt_count}, min_idx={tgt_min}, max_idx={tgt_max}, "
                      f"pose_idx={pose_idx}, pose_oob={pose_oob}")
        
        # 4. Raycasting Update
        occ_grids = torch.zeros(self.num_envs, grid_size, grid_size, grid_size, dtype=torch.float32, device=self.device)
        
        for i in range(self.num_envs):
            # Get valid target points for this env
            targets = pts_idx_all[i] # [N, 3]
            source = pose_idx_3D[i:i+1] # [1, 3]
            
            if len(targets) == 0:
                continue
                
            targets = torch.unique(targets, dim=0)
            
            # Mark hits (Occupancy) for GT update
            occ_grids[i, targets[:, 0], targets[:, 1], targets[:, 2]] = 1.0
            
            # Raycast (Free Space)
            # bresenham3D_pycuda returns points along the ray
            if PYCUDA_AVAILABLE:
                ray_cast_paths = bresenham3D_pycuda(pts_source=source, pts_target=targets, map_size=grid_size)
            else:
                # Fallback to Warp implementation
                # Note: bresenham3D_warp must be imported/available in utils
                from gennbv_lab.utils import bresenham3D_warp
                ray_cast_paths = bresenham3D_warp(pts_source=source, pts_target=targets, map_size=grid_size)
            
            # Update Log-Odds
            # Free space: -0.05
            if len(ray_cast_paths) > 0:
                self.prob_grid[i, ray_cast_paths[:, 0], ray_cast_paths[:, 1], ray_cast_paths[:, 2]] -= 0.05
            
            # Occupied space: Set to 1.0 (Max)
            self.prob_grid[i, targets[:, 0], targets[:, 1], targets[:, 2]] = 1.0
            
            # Debug logging (User requested)
            if i == 0 and (self.common_step_counter % 100 == 0):
                prob_sum = self.prob_grid[i].abs().sum().item()
                scanned_sum = self.scanned_gt_grid[i, ..., 3].sum().item()
                rays_count = ray_cast_paths.shape[0] if 'ray_cast_paths' in locals() else 0
                print(f"[DEBUG Coverage] Step {self.common_step_counter} Env {i}: "
                      f"Targets={len(targets)}, Rays={rays_count}, "
                      f"ProbSum={prob_sum:.2f}, ScannedSum={scanned_sum:.2f}")
            
        # 5. Update Tri-State Grid
        # {-1: Free, 0: Unknown, 1: Occupied}
        self.occ_grids_tri_cls = grid_occupancy_tri_cls(self.prob_grid, threshold_occu=0.5, threshold_free=0.0, return_tri_cls_only=True)
        
        # 6. Update Ground Truth Coverage (Oracle)
        # Only update if we see an occupied voxel in GT
        gt_occupancy = self.grid_gt[..., 3]
        
        self.scanned_gt_grid[..., 3] = torch.clamp(
            self.scanned_gt_grid[..., 3] + occ_grids * gt_occupancy,
            min=0.0, max=1.0
        )
            # - scanned_gt_grid[..., 3] = 1 (observed)
            # - scanned_gt_grid[..., 0-2] = coordinates?
            # Or scanned_gt_grid stores the *ground truth* values of observed voxels?
            
            # Original logic:
            # self.scanned_gt_grid[env_idx, traj_x, traj_y, traj_z] = self.grid_gt[env_idx, traj_x, traj_y, traj_z]
            

    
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
