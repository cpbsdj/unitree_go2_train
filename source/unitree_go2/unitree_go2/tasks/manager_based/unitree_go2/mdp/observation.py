"""Observation terms for Unitree Go2."""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation
from isaaclab.sensors import ContactSensor,ContactSensorCfg


def update_joint_pos_error_history(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
) -> None:
    """更新关节角度误差历史队列（在每次 step 后调用）。
    
    这个函数应该作为 event 在 step 后触发，用于更新历史误差队列。
    
    Args:
        env: 环境。
        asset_cfg: 机器人配置。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    
    # 获取当前关节位置
    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    
    # 获取最近一次 action
    last_action = env.action_manager.action[:, asset_cfg.joint_ids]
    
    # 计算目标关节角度
    scale = 0.5  # 与 joint_pos_error 函数保持一致
    default_joint_pos = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    target_joint_pos = default_joint_pos + last_action * scale
    
    # 计算当前误差
    current_error = target_joint_pos - current_joint_pos
    
    # 更新历史队列
    if not hasattr(env, "_joint_pos_error_history") or env._joint_pos_error_history is None:
        # 初始化：历史 = 当前误差（两帧都填当前值）
        env._joint_pos_error_history = current_error.clone()
    else:
        # 保存当前误差作为下一帧的"历史误差"
        env._joint_pos_error_history = current_error.clone()


def joint_pos_error(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """计算当前关节角度误差 = 最近一次 action 目标角度 - 当前关节角度。

    关节角度误差 = 最近一次放进 step 里的 action 角度 - 这一步 step 完之后的角度。

    Args:
        env: 环境。
        asset_cfg: 机器人配置。

    Returns:
        关节角度误差，形状为 (num_envs, num_joints)。

    注意：
        action 通过 use_default_offset=True 设置，所以 action 是相对 default 的偏移量。
        目标关节角度 = default_joint_pos + action * scale
    """
    asset: Articulation = env.scene[asset_cfg.name]

    # 获取当前关节位置 (step 完之后的角度)
    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]  # (N, num_joints)

    # 获取最近一次 action (mdp.last_action 返回的是归一化后的动作 [-1, 1])
    last_action = env.action_manager.action[:, asset_cfg.joint_ids]  # (N, num_joints)

    # 获取动作的 scale 值 (从 action 配置中获取)
    # 注意：这里假设所有关节的 scale 相同，从 cfg.actions.joint_pos.scale 获取
    # 如果需要精确值，可以从 env.cfg.actions.joint_pos.scale 获取
    scale = 0.5  # 根据 unitree_go2_env_cfg.py 中 joint_pos 的 scale=0.5

    # 获取 default joint 位置
    default_joint_pos = asset.data.default_joint_pos[:, asset_cfg.joint_ids]  # (N, num_joints)

    # 目标关节角度 = default + action * scale
    target_joint_pos = default_joint_pos + last_action * scale

    # 误差 = 目标 - 当前
    error = target_joint_pos - current_joint_pos

    return error


def joint_pos_error_history(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """获取历史关节角度误差（上一帧的误差）。

    历史关节角度误差就是再上一步的误差。

    Args:
        env: 环境。
        asset_cfg: 机器人配置。

    Returns:
        历史关节角度误差，形状为 (num_envs, num_joints)。

    注意：
        这个函数依赖于 env._joint_pos_error_history 队列。
        你需要在 UnitreeGo2Env 类中维护这个队列。
    """
    asset: Articulation= env.scene[asset_cfg.name]

    # 检查历史队列是否存在
    if not hasattr(env, "_joint_pos_error_history") or env._joint_pos_error_history is None:
        # 如果队列未初始化，返回全零（或当前误差）
        # 这样在第一帧时不会报错
        num_envs = asset.num_instances
        num_joints = asset.num_joints
        device = asset.device
        return torch.zeros((num_envs, num_joints), device=device)

    # 返回上一帧的误差（历史队列的第 0 个元素）
    return env._joint_pos_error_history



def feet_contact_force_and_touch(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("foot_contact_sensor"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """获取足端接触力 z 轴分量和接触标志。
    
    Args:
        env: 环境。
        sensor_cfg: 接触传感器配置。
        threshold: 接触力阈值（N），超过此值认为有接触。
    
    Returns:
        足端信息，形状为 (num_envs, num_feet * 2)。
        每足端包含 [contact_force_z, is_in_contact]。
        顺序: [FL_force, FL_touch, FR_force, FR_touch, RL_force, RL_touch, RR_force, RR_touch]
    """
    # 获取接触传感器
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    
    # 获取接触力 z 轴分量（世界坐标系）
    # net_forces_w 形状: (num_envs, num_bodies, 3)
    forces_z = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
    
    # 取绝对值（因为接触力通常为负，z轴向上）
    forces_z = torch.abs(forces_z)
    
    # 计算接触标志（力超过阈值）
    is_in_contact = (forces_z > threshold).float()
    
    # 拼接力和接触标志
    # 结果形状: (num_envs, num_feet * 2)
    result = torch.stack([forces_z, is_in_contact], dim=-1).view(forces_z.shape[0], -1)
    
    return result




def feet_height_scan(
    env: ManagerBasedRLEnv,
    fl_sensor_cfg: SceneEntityCfg = SceneEntityCfg("foot_height_scanner_fl"),
    fr_sensor_cfg: SceneEntityCfg = SceneEntityCfg("foot_height_scanner_fr"),
    rl_sensor_cfg: SceneEntityCfg = SceneEntityCfg("foot_height_scanner_rl"),
    rr_sensor_cfg: SceneEntityCfg = SceneEntityCfg("foot_height_scanner_rr"),
) -> torch.Tensor:
    """获取足端高度（通过 RayCaster 测量足端到地面的距离）。
    
    使用 4 个足端高度扫描器，分别测量每个足端到地面的距离。
    输出为负值表示足端在地面下方（穿透），正值表示足端在地面上方。
    
    Args:
        env: 环境。
        fl_sensor_cfg: 左前足高度扫描器配置。
        fr_sensor_cfg: 右前足高度扫描器配置。
        rl_sensor_cfg: 左后足高度扫描器配置。
        rr_sensor_cfg: 右后足高度扫描器配置。
    
    Returns:
        足端高度（到地面的距离），形状为 (num_envs, 4)。
        顺序: [FL, FR, RL, RR]
        正值: 足端在地面上方（悬空）
        负值: 足端穿透地面
        接近 0: 足端接触地面
    """
    from isaaclab.sensors import RayCaster
    
    # 获取 4 个高度扫描器
    fl_scanner: RayCaster = env.scene.sensors[fl_sensor_cfg.name]
    fr_scanner: RayCaster = env.scene.sensors[fr_sensor_cfg.name]
    rl_scanner: RayCaster = env.scene.sensors[rl_sensor_cfg.name]
    rr_scanner: RayCaster = env.scene.sensors[rr_sensor_cfg.name]
    
    # 获取射线起点（传感器位置）的 z 坐标
    # pos_w 形状: (num_envs, 3)
    fl_origin_z = fl_scanner.data.pos_w[:, 2]
    fr_origin_z = fr_scanner.data.pos_w[:, 2]
    rl_origin_z = rl_scanner.data.pos_w[:, 2]
    rr_origin_z = rr_scanner.data.pos_w[:, 2]
    
    # 获取射线击中点的 z 坐标
    # ray_hits_w 形状: (num_envs, num_rays, 3)
    # 假设每个扫描器只有 1 个射线，取第一个
    fl_hit_z = fl_scanner.data.ray_hits_w[:, 0, 2]
    fr_hit_z = fr_scanner.data.ray_hits_w[:, 0, 2]
    rl_hit_z = rl_scanner.data.ray_hits_w[:, 0, 2]
    rr_hit_z = rr_scanner.data.ray_hits_w[:, 0, 2]
    
    # 计算高度（距离）
    # 正值表示足端在地面之上，负值表示穿透地面
    fl_height = fl_origin_z - fl_hit_z
    fr_height = fr_origin_z - fr_hit_z
    rl_height = rl_origin_z - rl_hit_z
    rr_height = rr_origin_z - rr_hit_z
    
    # 拼接成 (num_envs, 4)
    heights = torch.stack([fl_height, fr_height, rl_height, rr_height], dim=-1)
    
    return heights
