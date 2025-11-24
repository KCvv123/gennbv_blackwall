from isaaclab.utils import configclass
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as TermTerm
import isaaclab.sim as sim_utils
import math
import os

# Define the spawn configuration separately so it can be reused
DRONE_USD_CFG = sim_utils.UrdfFileCfg(
    asset_path=os.path.join(os.path.dirname(__file__), "../../resources/robots/drone/cf2x.urdf"),
    fix_base=False,
    joint_drive=None,
    rigid_props=sim_utils.RigidBodyPropertiesCfg(
        disable_gravity=False,
        max_depenetration_velocity=10.0,
    ),
    articulation_props=sim_utils.ArticulationRootPropertiesCfg(
        enabled_self_collisions=False,
        solver_position_iteration_count=4,
        solver_velocity_iteration_count=0,
        fix_root_link=False,
    ),
)

@configclass
class DroneCfg(ArticulationCfg):
    """Configuration for the drone."""
    spawn = DRONE_USD_CFG
    init_state = ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0), # Start slightly higher
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={".*": 0.0},
    )
    actuators = {} # No actuators needed for direct state control, but required by class

@configclass
class ActionsCfg:
    """Action specifications for the environment."""
    # We will implement a custom action term for direct state control or velocity control
    # For now, we define a placeholder
    pass

@configclass
class ObservationsCfg:
    """Observation specifications for the environment."""
    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""
        # Define observation terms here
        # Example: base_pos, base_vel, etc.
        pass

@configclass
class EventCfg:
    """Configuration for events."""
    pass

@configclass
class RewardsCfg:
    """Reward terms for the environment."""
    term_1 = RewTerm(func=lambda env: 0.0, weight=1.0) # Placeholder

@configclass
class TerminationsCfg:
    """Termination terms for the environment."""
    time_out = TermTerm(func=lambda env: env.episode_length_buf >= env.max_episode_length, time_out=True)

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
    episode_length_s: float = 20.0
    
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
        
        # Spawn the drone asset (container)
        self.scene.drone_spawner = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Drone",
            spawn=DRONE_USD_CFG,
        )

        # Configure the articulation interface (pointing to the actual root link)
        self.scene.drone = DroneCfg(
            prim_path="{ENV_REGEX_NS}/Drone/base_link",
            spawn=None, # Already spawned above
        )
        
        # Add camera to drone
        self.scene.camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Drone/base_link/Camera",
            update_period=0.0,
            height=240,
            width=320,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=240.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)
            ),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.1), rot=(1.0, 0.0, 0.0, 0.0), convention="ros"),
        )

