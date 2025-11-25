"""Custom action terms for GenNBV drone control."""

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from collections.abc import Sequence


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


@configclass
class DroneVelocityActionCfg(ActionTermCfg):
    """Configuration for drone velocity action term."""
    class_type: type[ActionTerm] = DroneVelocityAction

