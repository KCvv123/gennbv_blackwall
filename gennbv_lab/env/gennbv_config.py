from isaaclab.utils import configclass
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as TermTerm
import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
import math
import os

# Define the spawn configuration separately so it can be reused
DRONE_USD_CFG = sim_utils.UrdfFileCfg(
    asset_path=os.path.join(os.path.dirname(__file__), "../../resources/robots/drone/cf2x.urdf"),
    fix_base=False,
    make_instanceable=False,  # Prevent instancing which can interfere with API application
    joint_drive=None,
    activate_contact_sensors=True,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        max_depenetration_velocity=10.0,
    ),
)

@configclass
class DroneCfg(RigidObjectCfg):
    """Configuration for the drone as a rigid object."""
    spawn = DRONE_USD_CFG
    init_state = RigidObjectCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0), # Start slightly higher
        rot=(1.0, 0.0, 0.0, 0.0),
    )

from isaaclab.managers import ActionTermCfg

from gennbv_lab.env.actions import DroneTeleportActionCfg

@configclass  
class ActionsCfg:
    """Action specifications for the environment."""
    # 6D Teleportation control: [x, y, z, yaw, pitch, roll] (Indices scaled to pose)
    # This matches the "Dense Discrete" action space of the original GenNBV
    teleport_pose: DroneTeleportActionCfg = DroneTeleportActionCfg(asset_name="drone")

from gennbv_lab.env.observations import (
    voxel_grid_obs,
    action_history,
    coverage_ratio_obs,
    stacked_grayscale_images,
)
from gennbv_lab.env.rewards import (
    surface_coverage_reward,
    path_length_penalty,
    collision_penalty,
    termination_penalty
)
from gennbv_lab.env.observations import (
    stacked_depth_images,
    action_history,
    coverage_ratio_obs,
    voxel_grid_obs
)

@configclass
class ObservationsCfg:
    """Observation specifications for the environment."""
    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""
        # Drone state observations
        drone_position = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("drone")})
        drone_orientation = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("drone")})
        drone_lin_vel = ObsTerm(func=mdp.root_lin_vel_w, params={"asset_cfg": SceneEntityCfg("drone")})
        drone_ang_vel = ObsTerm(func=mdp.root_ang_vel_w, params={"asset_cfg": SceneEntityCfg("drone")})
        
        # NBV-specific observations - use direct instantiation
        # stacked_depth = ObsTerm(func=stacked_depth_images, params={"sensor_cfg": SceneEntityCfg("camera"), "stack_size": 100})
        voxel_grid = ObsTerm(func=voxel_grid_obs)
        action_history_obs = ObsTerm(func=action_history, params={"history_length": 100})
        coverage_ratio = ObsTerm(func=coverage_ratio_obs)
        
        # Original GenNBV includes grayscale images in observation
        state_rgb = ObsTerm(func=stacked_grayscale_images, params={"stack_size": 100})
        
        def __post_init__(self):
            self.enable_corruption = False
            self.enable_corruption = False
            self.concatenate_terms = False # Disable concatenation to allow custom ordering in wrapper
    
    # Add policy group
    policy: PolicyCfg = PolicyCfg()

@configclass
class EventCfg:
    """Configuration for events."""
    pass

@configclass
class RewardsCfg:
    """Reward terms for the environment - NBV-specific."""
    # Main NBV reward: surface coverage increase
    # Original Scale: 1000.0 (Ratio-based)
    # The reward function itself should return the ratio delta.
    surface_coverage = RewTerm(func=surface_coverage_reward, weight=1000.0)
    
    # Efficiency rewards/penalties
    # path_length_penalty: -1.0 per step (or similar time penalty)
    # Original Scale: 5.0
    path_length = RewTerm(func=path_length_penalty, weight=5.0)
    
    # collision_penalty: -1.0 on collision
    # Original Scale: 1.0 (Wait, config says collision = -10? No, user said termination=50)
    # User Request: "coverage ratio×1000 + short-path=5 + termination=50"
    # Collision is usually handled via termination or separate penalty.
    # Let's keep collision at 1.0 (so -1.0 total) or adjust if needed.
    # Original config: collision = -10 (commented out?), termination = 50.
    # Let's stick to user request: termination=50.
    collision = RewTerm(func=collision_penalty, weight=1.0)
    
    # Termination penalty
    # termination_penalty returns -1.0. Weight 50.0 -> -50.0
    early_termination = RewTerm(func=termination_penalty, weight=50.0)

from gennbv_lab.env.terminations import episode_timeout

@configclass
class TerminationsCfg:
    """Termination terms for the environment."""
    time_out = TermTerm(func=episode_timeout, time_out=True)

@configclass
class GenNBVEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the GenNBV environment."""
    
    # Scene settings
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=5.0)
    
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    
    decimation: int = 1 # 50Hz control with 50Hz sim
    # Path to the ground truth voxel grid file
    # This file contains the 20x20x20 voxel grids for all training scenes
    voxel_grid_path: str = "data_gennbv/train/gt/train_houses3k_grid_gt.pt"
    scene_urdf_dir: str = "data_gennbv/train/urdf"
    
    episode_length_s: float = 20.0
    
    # Batch training settings
    scene_offset: int = 0 # Offset for scene ID selection (for batch training)
    scene_obj_dir: str = "data_gennbv/train/obj/houses3k"

    # Sensor range tuning (used to clamp invalid depth returns)
    max_depth_distance: float = 20.0
    # Whether to force the camera to look at the voxel center on reset (helps get signal early)
    use_reset_lookat: bool = True
    # Automatically disable the reset-lookat after this many env steps (0 = never disable)
    lookat_disable_step: int = 5000

    # Default spawn pose/action indices replicated from original config
    # Drone initial indices/pose (inside voxel grid, looking downward)
    init_action_idx: tuple[float, float, float, float, float, float] = (40.0, 40.0, 10.0, 0.0, 0.0, 0.0)
    init_pose_buf: tuple[float, float, float, float, float, float] = (
        0.0, 0.0, 3.0, 0.0, -0.5 * math.pi, 0.0
    )

    # Temporal stacking settings
    buffer_size: int = 100  # Number of frames to stack (Original GenNBV)
    
    def __post_init__(self):
        """Post initialization."""
        super().__post_init__()
        # Set viewer settings
        self.viewer.eye = [10.0, 0.0, 10.0]
        self.viewer.lookat = [0.0, 0.0, 0.0]
        
        # Simulation settings
        self.sim.dt = 0.02  # 50Hz
        self.sim.render_interval = 1
        self.sim.disable_contact_processing = False
        self.sim.use_gpu_pipeline = True
        self.sim.physx.use_gpu = True
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0
        )
        
        # Add drone to scene (ArticulationCfg handles URDF import and physics setup)
        self.scene.drone = DroneCfg(prim_path="{ENV_REGEX_NS}/Drone")
        
        # Add camera to drone
        self.scene.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Drone/base_link/Camera",
            update_period=0.0,
            height=64,
            width=64,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=32.0,
                focus_distance=400.0,
                horizontal_aperture=45.0,  # ~70 deg HFOV; widened to reduce missed geometry while keeping far=20
                clipping_range=(0.1, 20.0),  # keep short far to avoid Hydra saturation
            ),
            # Mount camera facing downward like the original GenNBV setup
            offset=CameraCfg.OffsetCfg(
                pos=(0.0, 0.0, 0.1),
                rot=(0.70710678, 0.70710678, 0.0, 0.0),  # ROS convention, +90 deg about X
                convention="ros",
            ),
            update_latest_camera_pose=True,
        )

        # Add a simple distant light for visibility in headless renders
        self.scene.light = AssetBaseCfg(
            prim_path="/World/light",
            spawn=sim_utils.DistantLightCfg(intensity=5000.0, color=(1.0, 1.0, 1.0)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 500.0)),
        )
        
        # Add contact sensor to drone
        self.scene.contact_sensor = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Drone/base_link",
            update_period=0.0,
            history_length=3,
            track_air_time=False,
        )
        
