"""Custom action terms for GenNBV drone control."""

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz
import numpy as np


class DroneVelocityAction(ActionTerm):
    """Action term that applies velocity commands to the drone rigid body.
    
    This action term accepts 5D actions: [vx, vy, vz, yaw_rate, pitch_rate]
    and directly sets the drone's velocity.
    """
    
    cfg: "DroneVelocityActionCfg"
    _asset: object
    _body_idx: int
    
    def __init__(self, cfg: "DroneVelocityActionCfg", env):
        super().__init__(cfg, env)
        
        # Get the drone asset
        self._asset = env.scene[cfg.asset_name]
        
        # Get the base_link body index
        self._body_idx = self._asset.find_bodies("base_link")[0][0]
        
    @property
    def action_dim(self) -> int:
        """Dimension of the action term: 5 for [vx, vy, vz, yaw_rate, pitch_rate]"""
        return 5
        
    @property
    def raw_actions(self) -> torch.Tensor:
        """The input/raw actions sent to the term."""
        return self._raw_actions
        
    @property
    def processed_actions(self) -> torch.Tensor:
        """The actions computed by the term after applying any processing."""
        return self._processed_actions
        
    def process_actions(self, actions: torch.Tensor):
        """Process the raw actions and store them.
        
        Args:
            actions: The input actions with shape (num_envs, 5).
                     Format: [vx, vy, vz, yaw_rate, pitch_rate]
        """
        # Store raw actions
        self._raw_actions = actions.clone()
        
        # Clamp actions to reasonable ranges
        # Velocity limits: +/- 2 m/s for translation, +/- 1 rad/s for rotation
        self._processed_actions = actions.clone()
        self._processed_actions[:, :3] = torch.clamp(actions[:, :3], -2.0, 2.0)  # Linear velocity
        self._processed_actions[:, 3:] = torch.clamp(actions[:, 3:], -1.0, 1.0)  # Angular velocity
        
    def apply_actions(self):
        """Apply the processed actions to set drone velocities."""
        # Get current state
        root_state = self._asset.data.root_state_w
        
        # Extract linear and angular velocities from actions
        lin_vel_commands = self._processed_actions[:, :3]  # [vx, vy, vz]
        
        # For angular velocity, we only control yaw and pitch
        # Convert yaw_rate and pitch_rate to angular velocity vector
        yaw_rate = self._processed_actions[:, 3]
        pitch_rate = self._processed_actions[:, 4]
        
        # Create angular velocity vector [roll_rate, pitch_rate, yaw_rate]
        # We don't control roll, so set it to 0
        ang_vel_commands = torch.zeros((self._env.num_envs, 3), device=self._env.device)
        ang_vel_commands[:, 1] = pitch_rate  # Pitch
        ang_vel_commands[:, 2] = yaw_rate     # Yaw
        
        # Set the velocity directly on the rigid body
        # Note: This is a simplified approach - in a real scenario you'd compute forces/torques
        self._asset.write_root_velocity_to_sim(
            torch.cat([lin_vel_commands, ang_vel_commands], dim=-1)
        )


class DroneTeleportAction(ActionTerm):
    """Action term that teleports the drone to a new pose based on 6D discrete-like input.
    
    This matches the original GenNBV "Dense Discrete" action space.
    Input: [idx_x, idx_y, idx_z, idx_yaw, idx_pitch, idx_roll] (Continuous values treated as indices)
    Logic: pose = action * unit + low
    """
    
    cfg: "DroneTeleportActionCfg"
    _asset: object
    
    def __init__(self, cfg: "DroneTeleportActionCfg", env):
        super().__init__(cfg, env)
        self._asset = env.scene[cfg.asset_name]
        
        # Constants from original config_gennbv_train.py
        # clip_pose_low = [-8., -8., 0.1, 0., -1/2*pi, 0.]
        # action_unit = [0.2, 0.2, 0.2, 0., 1/12*np.pi, 1/6*np.pi]
        self.action_low = torch.tensor([-8.0, -8.0, 0.1, 0.0, -0.5 * np.pi, 0.0], device=env.device)
        self.action_unit = torch.tensor([0.2, 0.2, 0.2, 0.0, 1/12 * np.pi, 1/6 * np.pi], device=env.device)
        
        # Clip limits for indices (approximate based on original config)
        # clip_pose_idx_up = [80, 80, 50, 0, 12, 12]
        self.idx_low = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], device=env.device)
        self.idx_up = torch.tensor([80.0, 80.0, 50.0, 0.0, 12.0, 12.0], device=env.device)

    @property
    def action_dim(self) -> int:
        return 6
        
    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions
        
    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions
        
    def process_actions(self, actions: torch.Tensor):
        # Store raw actions
        self._raw_actions = actions.clone()
        
        # 1. Clip "indices" to valid range
        clipped_indices = torch.max(torch.min(actions, self.idx_up), self.idx_low)
        
        # 2. Convert indices to physical pose
        # pose = indices * unit + low
        # Format: [x, y, z, yaw, pitch, roll] (Note: Original might be different order, checking env_train_gennbv.py)
        # Original: init_pose_buf = [0., 0., 10.1, 0., 90 / 180 * np.pi, 0.] -> x, y, z, ?, pitch, ?
        # Original set_state:
        # position = actions[..., 0:3] (if not polar)
        # heading = actions[..., 3:]
        # quat = quat_from_euler_xyz(heading[..., 0], heading[..., 1], heading[..., 2])
        # So order is [x, y, z, roll, pitch, yaw] (Euler XYZ)
        
        # Wait, original config:
        # clip_pose_low = [-8., -8., 0.1, 0., -1/2*pi, 0.]
        # action_unit = [0.2, 0.2, 0.2, 0., 1/12*np.pi, 1/6*np.pi]
        # 4th element unit is 0. -> Fixed?
        # 5th element unit is 15 deg.
        # 6th element unit is 30 deg.
        
        # Let's assume [x, y, z, roll, pitch, yaw] based on quat_from_euler_xyz usage.
        
        self._processed_actions = clipped_indices * self.action_unit + self.action_low
        
    def apply_actions(self):
        # Apply pose directly to root state
        root_state = self._asset.data.root_state_w.clone()
        
        # Position
        # Apply environment origin offset
        env_origins = self._env.scene.env_origins
        root_state[:, :3] = self._processed_actions[:, :3] + env_origins
        
        # Orientation (Euler -> Quat)
        # processed_actions[:, 3:] is [roll, pitch, yaw]
        roll = self._processed_actions[:, 3]
        pitch = self._processed_actions[:, 4]
        yaw = self._processed_actions[:, 5]
        
        quat = quat_from_euler_xyz(roll, pitch, yaw)
        root_state[:, 3:7] = quat
        
        # Zero out velocities for teleportation
        root_state[:, 7:] = 0.0
        
        # Write to simulation
        self._asset.write_root_state_to_sim(root_state)


@configclass
class DroneVelocityActionCfg(ActionTermCfg):
    """Configuration for drone velocity action term."""
    class_type: type[ActionTerm] = DroneVelocityAction


@configclass
class DroneTeleportActionCfg(ActionTermCfg):
    """Configuration for drone teleport action term."""
    class_type: type[ActionTerm] = DroneTeleportAction

