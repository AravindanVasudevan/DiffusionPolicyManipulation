from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from Utils.tasks import TEXT_TEMPLATES  # noqa: F401




class PickPlaceCommand(CommandTerm):

    cfg: PickPlaceCommandCfg

    def __init__(self, cfg: PickPlaceCommandCfg, env: ManagerBasedRLEnv):

        super().__init__(cfg, env)
        self.object_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    @property
    def command(self):

        """Commanded object index as (N, 1) float -> recorded as obs/command."""

        return self.object_idx.float().unsqueeze(-1)

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids):

        idx = torch.randint(len(self.cfg.object_names), (len(env_ids),), device=self.device)
        self.object_idx[env_ids] = idx

    def _update_command(self):
        pass

    def set_object(self, object_name: str, env_ids=None):

        env_ids = env_ids if env_ids is not None else slice(None)
        self.object_idx[env_ids] = self.cfg.object_names.index(object_name)

@configclass
class PickPlaceCommandCfg(CommandTermCfg):

    class_type: type = PickPlaceCommand
    object_names: list[str] = None
    resampling_time_range: tuple[float, float] = (1e9, 1e9)