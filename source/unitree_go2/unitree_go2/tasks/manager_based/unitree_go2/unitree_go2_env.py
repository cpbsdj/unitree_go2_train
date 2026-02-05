"""Unitree Go2 environment for Isaac-Lab (external manager-based, rsl-rl)."""

from __future__ import annotations
import torch

from .unitree_go2_env_cfg import UnitreeGo2EnvCfg
from isaaclab.envs import ManagerBasedRLEnv




class UnitreeGo2Env(ManagerBasedRLEnv):
    """Unitree Go2 environment with external manager-based workflow."""

    cfg: UnitreeGo2EnvCfg

    def __init__(self, cfg: UnitreeGo2EnvCfg, **kwargs):
        """Initialize the environment."""
        super().__init__(cfg, **kwargs)
        


    