"""Unitree Go2 environment for Isaac-Lab (external manager-based, rsl-rl)."""

from __future__ import annotations
import torch

from .unitree_go2_v0_env_cfg import UnitreeGo2V0EnvCfg
from isaaclab.envs import ManagerBasedRLEnv




class UnitreeGo2V0Env(ManagerBasedRLEnv):
    """Unitree Go2 environment with external manager-based workflow."""

    cfg: UnitreeGo2V0EnvCfg

    def __init__(self, cfg: UnitreeGo2V0EnvCfg, **kwargs):
        """Initialize the environment."""
        super().__init__(cfg, **kwargs)
        


    