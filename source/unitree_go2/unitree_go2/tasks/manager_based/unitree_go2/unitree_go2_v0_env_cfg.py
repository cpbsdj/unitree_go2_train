# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import torch
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg,ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns

from . import mdp
from .mdp import observation as mdp_obs



##
# Pre-defined configs
##

#from unitree_go2.unitree_go2.assets import GO2_CFG
from unitree_go2.assets import GO2_CFG

##
# Scene definition
##


@configclass
class UnitreeGo2SceneCfg(InteractiveSceneCfg):
    """Configuration for a unitree-go2 scene."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # robot
    robot: ArticulationCfg = GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )

    # contact sensor
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*_(hip|thigh|calf)",
        track_air_time=False,
        history_length=1,
        debug_vis=False,
    )
    # foot_contact_sensor: ContactSensorCfg = ContactSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/.*_foot",
    #     track_air_time=True,  # 跟踪腾空时间
    #     history_length=3,
    # )
    # height_scanner = RayCasterCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/base",
    #     offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
    #     ray_alignment="yaw",
    #     pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
    #     debug_vis=False,
    #     mesh_prim_paths=["/World/ground"],
    # )
    


    # foot_height_scanner_fl: RayCasterCfg = RayCasterCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/FL_foot",
    #     offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),  # 从足端中心发射
    #     ray_alignment="base",  # 沿法线方向（向下）
    #     pattern_cfg=patterns.GridPatternCfg(resolution=0.01, size=(0.01, 0.01)),  # 单点
    #     debug_vis=False,
    #     mesh_prim_paths=["/World/ground"],
    # )
    # foot_height_scanner_fr: RayCasterCfg = RayCasterCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/FR_foot",
    #     offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
    #     ray_alignment="base",
    #     pattern_cfg=patterns.GridPatternCfg(resolution=0.01, size=(0.01, 0.01)),
    #     debug_vis=False,
    #     mesh_prim_paths=["/World/ground"],
    # )
    # foot_height_scanner_rl: RayCasterCfg = RayCasterCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/RL_foot",
    #     offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
    #     ray_alignment="base",
    #     pattern_cfg=patterns.GridPatternCfg(resolution=0.01, size=(0.01, 0.01)),
    #     debug_vis=False,
    #     mesh_prim_paths=["/World/ground"],
    # )
    # foot_height_scanner_rr: RayCasterCfg = RayCasterCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/RR_foot",
    #     offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
    #     ray_alignment="base",
    #     pattern_cfg=patterns.GridPatternCfg(resolution=0.01, size=(0.01, 0.01)),
    #     debug_vis=False,
    #     mesh_prim_paths=["/World/ground"],
    # )

##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # 12 个关节的目标角度偏移量（-1~1 映射到 scale）
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],  # 12 关节
        scale=0.25,               # 动作 [-1,1] 对应 ±0.25 rad 偏移
        use_default_offset=True,  # 以当前 default pos 为基准
    )



from isaaclab.managers import CommandTermCfg
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg
from isaaclab.managers import SceneEntityCfg


@configclass
class UnitreeGo2CommandsCfg:
    """Command generators for Unitree Go2."""

    base_velocity = UniformVelocityCommandCfg(
        asset_name="robot",               # 要控制的对象
        resampling_time_range=(4.0, 6.0), # 每隔 4-6 s 重新采样一次
        rel_standing_envs=0.05,           # 5% 概率静止
        rel_heading_envs=1.0,             # 100% 使用 heading 指令（机器人会先转向目标方向，再前进）
        heading_command=True,             # 用 heading 误差算角速度
        heading_control_stiffness=0.5,    # heading PID 比例
        debug_vis=True,                   # 可视化目标方向（蓝色和绿色箭头）
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),        # x 线速度范围  m/s
            lin_vel_y=(-0.5, 0.5),        # y 线速度范围  m/s
            ang_vel_z=(-1.57, 1.57),      # yaw 角速度范围 rad/s（当rel_heading_envs=1.0时这一项仅作pd输出上限作用）
            heading=(-3.14, 3.14),        # heading 目标范围  rad（世界坐标系中的角度）
        ),
    )




@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""
        
        # ----------- 线速度 (vx, vy) 合起来 -----------
        #cmd_lin_vel = ObsTerm(
        #    func=mdp.generated_commands,
        #    scale=0.05,                                                                                 #TODO 没有channel参数，没办法给速度和角速度设置不同的系数值
        #    params={"command_name": "base_velocity"},  # 只取 0,1 通道
        #)

        # ----------- command -----------
        cmd_ang_vel       = ObsTerm(func=mdp.generated_commands,
                                    scale=0.25,
                                    params={"command_name": "base_velocity"},)                                                    #命令需要先注册

        # ----------- base -----------        
        base_gravity_proj = ObsTerm(func=mdp.body_projected_gravity_b,                                   #TODO 这里本来是欧拉角
                                    params={"asset_cfg": SceneEntityCfg("robot", body_names=["base"])},
                                    scale=1.0,)

        base_ang_vel          = ObsTerm(func=mdp.base_ang_vel,                      scale=1.0)           #现在是base坐标系下的角速度，不知道是否换成world系下的四元数表示更好（A：应该就是用base系下的角速度，用imu测量值）
        
        # height_scan = ObsTerm(
        #     func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=(-1.0, 1.0),
        #     scale=1.0,
        # )

        # ----------- 关节角度 -----------
        joint_pos             = ObsTerm(func=mdp.joint_pos_rel,                     scale=1.0)

        # ----------- 关节角度误差 与 历史关节角度误差 -----------
        # joint_pos_err         = ObsTerm(func=mdp_obs.joint_pos_error,               scale=1.0)                                     #TODO 是否需要自己写一个历史函数
        # joint_pos_err_hist    = ObsTerm(func=mdp_obs.joint_pos_error_history,       scale=1.0)
        
        # ----------- 关节角速度 -----------
        joint_vel             = ObsTerm(func=mdp.joint_vel_rel,                     scale=0.1)           

        # -------------- 关节角速度误差 与 历史关节角速度误差 --------------
        # joint_vel_err      = ObsTerm(func=joint_vel_error,      scale=0.1)
        # joint_vel_err_hist = ObsTerm(func=joint_vel_error_history, scale=0.1)                          #TODO 记得加上critic项

        # ----------- action -----------
        last_action           = ObsTerm(func=mdp.last_action,                       scale=1.0)
        # last2_action        = ObsTerm(func=last_action_hist,                      scale=1.0) 

        # ----------- 网络估计项 -----------
        # feet_height = ObsTerm(
        #     func=mdp_obs.feet_height_scan,
        #     params={
        #         "fl_sensor_cfg": SceneEntityCfg("foot_height_scanner_fl"),
        #         "fr_sensor_cfg": SceneEntityCfg("foot_height_scanner_fr"),
        #         "rl_sensor_cfg": SceneEntityCfg("foot_height_scanner_rl"),
        #         "rr_sensor_cfg": SceneEntityCfg("foot_height_scanner_rr"),
        #     },
        #     clip=(-1.0, 1.0),  # 根据足端高度范围调整
        #     scale=1.0,  # 根据高度范围调整，例如 2.0 表示归一化
        # )

        base_lin_vel_est      = ObsTerm(func=mdp.base_lin_vel,                      scale=1.0)           # TODO 换成自定义估计器
        
        # feet_contact = ObsTerm(
        #     func=mdp_obs.feet_contact_force_and_touch,
        #     params={
        #         "sensor_cfg": SceneEntityCfg("foot_contact_sensor"),
        #         "threshold": 1.0,         # 接触力阈值 1N
        #     },
        #     scale=0.02,                   # 力的 scale，假设最大力 100N，归一化到 [-1, 1]
        # )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        # ----------- command -----------
        cmd_ang_vel       = ObsTerm(func=mdp.generated_commands,
                                    scale=0.25,
                                    params={"command_name": "base_velocity"},)                                                   

        # ----------- base -----------        
        base_gravity_proj = ObsTerm(func=mdp.body_projected_gravity_b,                                   
                                    params={"asset_cfg": SceneEntityCfg("robot", body_names=["base"])},
                                    scale=1.0,)

        base_ang_vel          = ObsTerm(func=mdp.base_ang_vel,                      scale=1.0)           
        
        # height_scan = ObsTerm(
        #     func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=(-1.0, 1.0),
        #     scale=1.0,
        # )

        # ----------- 关节角度 -----------
        joint_pos             = ObsTerm(func=mdp.joint_pos_rel,                     scale=1.0)

        # ----------- 关节角度误差 与 历史关节角度误差 -----------
        # joint_pos_err         = ObsTerm(func=mdp_obs.joint_pos_error,               scale=1.0)                                    
        # joint_pos_err_hist    = ObsTerm(func=mdp_obs.joint_pos_error_history,       scale=1.0)
        
        # ----------- 关节角速度 -----------
        joint_vel             = ObsTerm(func=mdp.joint_vel_rel,                     scale=0.1)           

        # ----------- action -----------
        last_action           = ObsTerm(func=mdp.last_action,                       scale=1.0)

        # ----------- 网络估计项 -----------
        # feet_height = ObsTerm(
        #     func=mdp_obs.feet_height_scan,
        #     params={
        #         "fl_sensor_cfg": SceneEntityCfg("foot_height_scanner_fl"),
        #         "fr_sensor_cfg": SceneEntityCfg("foot_height_scanner_fr"),
        #         "rl_sensor_cfg": SceneEntityCfg("foot_height_scanner_rl"),
        #         "rr_sensor_cfg": SceneEntityCfg("foot_height_scanner_rr"),
        #     },
        #     clip=(-1.0, 1.0), 
        #     scale=1.0,  
        # )

        base_lin_vel_est      = ObsTerm(func=mdp.base_lin_vel,                      scale=1.0)           
        
        # feet_contact = ObsTerm(
        #     func=mdp_obs.feet_contact_force_and_touch,
        #     params={
        #         "sensor_cfg": SceneEntityCfg("foot_contact_sensor"),
        #         "threshold": 1.0,        
        #     },
        #     scale=0.02,                  
        # )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # 对外暴露的观测组
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()



def reset_joints_fixed_then_noise(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    position_dict: dict[str, float],
    noise_range: tuple[float, float] = (-0.05, 0.05),
    velocity: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    asset: Articulation = env.scene[asset_cfg.name]
    device = asset.device
    N = len(env_ids)
    # 1. 先写死
    pos = torch.empty(N, asset.num_joints, device=device)
    for i, name in enumerate(asset.joint_names):
        pos[:, i] = position_dict.get(name, 0.0)
    # 2. 再加小扰动
    noise = torch.rand_like(pos) * (noise_range[1] - noise_range[0]) + noise_range[0]
    pos += noise
    vel = torch.full_like(pos, velocity)
    # 3. 写进仿真
    asset.write_joint_state_to_sim(pos, vel, env_ids=env_ids)



@configclass
class EventCfg:
    """Configuration for events."""
    
    # ---------- 初始状态 ----------
    reset_joints_noise = EventTerm(
        func=reset_joints_fixed_then_noise,
        mode="reset",
        params={
            "position_dict": {
                "FL_hip_joint": 0.0,
                "RL_hip_joint": 0.0,
                "FR_hip_joint": 0.0,
                "RR_hip_joint": 0.0,
                "FL_thigh_joint": -0.8,
                "RL_thigh_joint": -0.8,
                "FR_thigh_joint": -0.8,
                "RR_thigh_joint": -0.8,
                "FL_calf_joint": 1.6,
                "RL_calf_joint": 1.6,
                "FR_calf_joint": 1.6,
                "RR_calf_joint": 1.6,
            },
            "noise_range": (-0.05, 0.05),  # ±0.05 rad
            "velocity": 0.0,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )


    # ---------- base 姿态小扰动 ----------
    reset_base_orientation = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"roll": (-0.1, 0.1), "pitch": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
            "velocity_range": {},
        },
    )

    update_joint_error_history = EventTerm(
        func=mdp.update_joint_pos_error_history,
        mode="interval",
        interval_range_s=(0.0, 0.0),  # 每步都触发
        params={
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )




def joint_deviation_gaussian(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma_sq: float = 0.25,        # 0.25 对应原式 0.25
) -> torch.Tensor:
    """exp( -x^2 / 0.25 )，x = 各关节偏离默认位置的 L2 范数平方"""
    asset: Articulation = env.scene[asset_cfg.name]
    dev = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    # 每关节平方和 -> 每 env 一个标量
    x2 = torch.sum(dev ** 2, dim=1)
    return torch.exp(-x2 / sigma_sq)


def lin_vel_z_world_l2(env: ManagerBasedRLEnv,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Penalize *world* z-axis linear velocity using L2 squared kernel."""
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_w[:, 2])


def stand_still_cond(env: ManagerBasedRLEnv,
                     asset_cfg: SceneEntityCfg,
                     command_name: str = "base_velocity",
                     threshold_sq: float = 0.15,
                     ) -> torch.Tensor:
    """
    仅当 v_xy**2 < threshold_sq 时才惩罚关节偏离初始位置
    """
    # ---- 取指令 ----
    commands = env.command_manager.get_command(command_name)        # (N,3) [vx,vy,wz]
    vx,vy     = commands[:, 0], commands[:, 1]
    v_sq      = vx**2 + vy**2                                     # (N,)

    # ---- 取关节位置 ----
    robot: Articulation = env.scene[asset_cfg.name]
    q     = robot.data.joint_pos[:, asset_cfg.joint_ids]      # (N,12)

    # ---- 初始位置（default pos） ----
    q_init = robot.data.default_joint_pos[:, asset_cfg.joint_ids]

    # ---- 误差 ----
    err_sq = torch.sum(torch.abs(q - q_init), dim=1)                  # (N,)

    # ---- 条件惩罚 ----
    penalty = torch.where(v_sq < threshold_sq, err_sq, torch.zeros_like(err_sq))
    return penalty


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # 1. 跟踪线速度 (v_des - v_x)^2  系数 2.0
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=2.0,
        params={"std": 0.25, "command_name": "base_velocity"},
    )

    # 2. 跟踪角速度 (ω_des - ω_z)^2  系数 1.0
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=1.0,
        params={"std": 0.25, "command_name": "base_velocity"},
    )

    # 3. 躯干高度 z 奖励  (z - 0.3)^2  系数 1.5       #注意：目标高度使用了 0.32m 而非 0.42m
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=2.0,
        params={"target_height": 0.32},
    )

    # 4. 腾空时间（airtime）（f=0 时给正奖励）                                            #TODO mdp库里只有contact_force函数，腾空时间函数得自己写
    #air_time = RewTerm(
        #func=mdp.air_time_positive,
        #weight=1.5,
        #params={"sensor_cfg": SceneEntityCfg("robot"), "threshold": 0.3},
    #)

    # 5. 关节位置偏离初始姿态  系数 0.35
    joint_pos = RewTerm(
        func=joint_deviation_gaussian,
        weight=0.35,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
    )

    # 6. 线振动（z 方向线速度）系数 -2.0
    lin_vibration = RewTerm(
        func=lin_vel_z_world_l2,
        weight=-2.0,
    )

    # 7. 角振动（roll/pitch 角速度）系数 -0.05
    ang_vibration = RewTerm(
        func=mdp.ang_vel_xy_l2,
        weight=-0.05,
    )

    # 8. 躯干姿态（roll/pitch）系数 -5.5
    orientation = RewTerm(
        func=mdp.flat_orientation_l2,                                     #TODO 指导书上是欧拉角fi_xy，这里改成了flat_orientation_l2
        weight=-5.5,
    )

    # 9. 关节速度  系数 -1e-4
    joint_speed = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
    )

    # 10. 关节力矩  系数 -2e-4
    joint_torques = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-2e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
    )

    # 11. 关节角加速度  系数 -2.5e-7                                        #TODO 跟书上的用角速度差分算的相比，这里的系数理论上应该是2.5e-7乘以(dt^2)，但目前先不改了
    joint_accel = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
    )

    # 12. 动作速率 (q_des_t - q_des_{t-1})^2  系数 -0.01
    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.01,
    )

    # 13. 碰撞（脚碰地以外的 contact）系数 -1.0
    body_contact = RewTerm(
        func=mdp.undesired_contacts,          
        weight=-1.0,
        params={
            "threshold": 0.0,                                    
            "sensor_cfg": SceneEntityCfg("contact_sensor"),
        },
    )

    # 14. 静止模式奖励 -1.0                                                        
    stand_still = RewTerm(
        func=stand_still_cond,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"]),
            "threshold_sq": 0.15,
        },
    )

    # 15. 关节限位惩罚                                                                #TODO 指导书上写的是超出limit的个数，这里官方函数库里给的是超出limit的值的绝对值的总和
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"])},
    )



@configclass
class TerminationsCfg:
    """Termination terms."""

    # 时间到
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # 机器人 base z 过低（触地 / 摔倒）
    base_below_ground = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.2},                                 # 0.2m就判摔
    )

    # 可选：关节超限也终止
    joint_pos_out_of_limits = DoneTerm(
        func=mdp.joint_pos_out_of_manual_limit,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "bounds": (-3.5, 3.5),                                      # rad，根据 URDF 限位再留一点余量
        },
    )


##
# Environment configuration
##


@configclass
class UnitreeGo2V0EnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: UnitreeGo2SceneCfg = UnitreeGo2SceneCfg(num_envs=4096, env_spacing=4.0)
    commands: UnitreeGo2CommandsCfg = UnitreeGo2CommandsCfg()
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2                                             #TODO 指导书上写的是4
        self.episode_length_s = 5
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation


@configclass
class UnitreeGo2EnvV0CfgPlay(UnitreeGo2V0EnvCfg):
    """Configuration for playing with trained policy."""
    
    # 禁用域随机化
    events = EventCfg()