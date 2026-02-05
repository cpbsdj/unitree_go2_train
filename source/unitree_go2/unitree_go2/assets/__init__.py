"""
Assets configuration for Unitree Go2
"""
from pathlib import Path
import os

#import omni.isaac.lab.sim as sim_utils
#from omni.isaac.lab.assets import ArticulationCfg, AssetBaseCfg
#from omni.isaac.lab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg,ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# ------------------------------------------------------------------
# 路径常量（相对于本文件）
# ------------------------------------------------------------------
_ASSETS_DIR = Path(__file__).parent
#GO2_USD_PATH = _ASSETS_DIR / "robots" / "go2" / "go2.usd"
#ISAACLAB_ASSETS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
URDF_PATH = _ASSETS_DIR / "robots" / "go2" / "go2_description.urdf"

# ------------------------------------------------------------------
# 机器人 Articulation 配置
# ------------------------------------------------------------------
GO2_CFG = ArticulationCfg(
    # prim 路径占位符，必须与场景里的 robot prim 一致
    #prim_path="{ENV_REGEX_NS}/Robot",
    
    # 如何 spawn
#    spawn=sim_utils.UsdFileCfg(
#        usd_path=str(GO2_USD_PATH),
#        activate_contact_sensors=True,   # 需要 foot contact 时打开
#    ),

    spawn=sim_utils.UrdfFileCfg(
        fix_base=False,
        merge_fixed_joints=True,
        replace_cylinders_with_capsules=False,
        asset_path=str(URDF_PATH),                #asset_path=f"{ISAACLAB_ASSETS_DIR}\\unitree_go2\\assets\\robots\\go2\\go2_description.urdf",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)
        ),
    ),
    
    # 初始状态
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.42),          # 底盘离地 42 cm
        rot=(1.0, 0.0, 0.0, 0.0),      # 无旋转
        joint_pos={                      # 站立姿态，对应 Go2 12 关节 order
            ".*_hip_joint": 0.0,
            ".*_thigh_joint": 0.8,
            ".*_calf_joint": -1.6,
        },
         joint_vel={".*": 0.0},
    ),

    soft_joint_pos_limit_factor=0.9,

    # 驱动器参数
    actuators={
        "legs": DCMotorCfg(
            joint_names_expr=[".*"],
            effort_limit=23.5,
            saturation_effort=23.5,
            velocity_limit=30.0,
            stiffness=25.0,
            damping=0.5,
            friction=0.0,
        ),
    },
)



# ------------------------------------------------------------------
# 导出列表（方便 from unitree_go2.assets import *）
# ------------------------------------------------------------------
__all__ = ["GO2_CFG","GO2_USD_PATH"]
