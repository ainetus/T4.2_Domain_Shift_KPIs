"""Actor-critic policy of the ECML 2026 starterkit.

Adapted from the starterkit's ``reinforcement_learning/my_policy.py`` (MIT license,
``assets/ecml2026/LICENSE``) with unchanged parameter names, plus a masked forward
pass. Input: the :class:`FastTreeObsBuilder` features (36) then the action mask (5).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    def __init__(self,
                 obs_size: int = 36,
                 n_actions: int = 5,
                 hidden_size: int = 128,
                 num_hidden_layers: int = 3):
        super().__init__()
        self.obs_size = obs_size
        self.n_actions = n_actions
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        layers: List[nn.Module] = [nn.Linear(obs_size, hidden_size), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_size, hidden_size), nn.Tanh()]
        self.trunk = nn.Sequential(*layers)
        self.policy_head = nn.Linear(hidden_size, n_actions)
        self.value_head = nn.Linear(hidden_size, 1)
        self._orthogonal_init()

    def _orthogonal_init(self) -> None:
        for module in self.trunk:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    # ------------------------------------------------------------------
    # Forward passes
    # ------------------------------------------------------------------

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(features)
        return self.policy_head(hidden), self.value_head(hidden).squeeze(-1)

    def masked_forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Logits with the invalid actions at ``-inf``, and values, from observations with mask."""
        features = obs[..., : self.obs_size]
        mask = obs[..., self.obs_size: self.obs_size + self.n_actions]
        logits, values = self(features)
        return logits.masked_fill(mask < 0.5, float("-inf")), values

    # ------------------------------------------------------------------
    # Flatland policy interface (greedy)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def act(self, observation: Any, **kwargs) -> int:
        obs = torch.as_tensor(np.asarray(observation, dtype=np.float32))
        logits, _ = self.masked_forward(obs)
        return int(logits.argmax(dim=-1).item())

    @torch.no_grad()
    def act_many(self, handles: List[int], observations: List[Any], **kwargs) -> Dict[int, int]:
        if not handles:
            return {}
        obs = torch.as_tensor(np.stack([np.asarray(o, dtype=np.float32) for o in observations]))
        logits, _ = self.masked_forward(obs)
        return {handle: int(a) for handle, a in zip(handles, logits.argmax(dim=-1).tolist())}

    # ------------------------------------------------------------------
    # Checkpoints
    # ------------------------------------------------------------------

    def config(self) -> dict:
        return {"obs_size": self.obs_size, "n_actions": self.n_actions,
                "hidden_size": self.hidden_size, "num_hidden_layers": self.num_hidden_layers}

    def save(self, path: str, extra: Optional[dict] = None) -> None:
        """Same layout as the starterkit checkpoint (``{"model": state_dict}``), plus the config."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({"model": self.state_dict(), "config": self.config(), **(extra or {})}, path)

    def load(self, path: str) -> None:
        # weights_only=False: the starterkit checkpoint stores more than tensors
        ckpt = torch.load(path, weights_only=False, map_location="cpu")
        self.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)

    @classmethod
    def from_checkpoint(cls, path: str) -> "ActorCritic":
        ckpt = torch.load(path, weights_only=False, map_location="cpu")
        policy = cls(**ckpt.get("config", {}))
        policy.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        return policy


def arrived(agent: Any) -> bool:
    """Whether a train reached its target, for flatland-rl 4.2.x and later versions.

    flatland-rl > 4.2.6 no longer updates ``agent.state`` by default and marks
    arrivals with ``target_entry_point``; 4.2.x sets ``agent.state`` to DONE (6).
    """
    if hasattr(agent, "target_entry_point"):
        return agent.target_entry_point is not None
    return int(getattr(agent.state, "value", agent.state)) == 6
