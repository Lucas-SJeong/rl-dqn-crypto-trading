"""PyTorch Q-Network (MLP / Dueling + optional LayerNorm) and action-value utilities."""

import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Feedforward MLP or Dueling Q-network approximating Q(s, a; theta)."""

    def __init__(
        self,
        n_state: int = 16,
        n_actions: int = 3,
        hidden_units: int = 128,
        dueling: bool = True,
        layer_norm: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_state = int(n_state)
        self.n_actions = int(n_actions)
        self.dueling = bool(dueling)

        layers = []
        in_dim = self.n_state
        for _ in range(2):
            layers.append(nn.Linear(in_dim, hidden_units))
            if layer_norm:
                layers.append(nn.LayerNorm(hidden_units))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_units
        self.backbone = nn.Sequential(*layers)

        if self.dueling:
            self.value_head = nn.Linear(hidden_units, 1)
            self.adv_head = nn.Linear(hidden_units, self.n_actions)
        else:
            self.q_head = nn.Linear(hidden_units, self.n_actions)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        # Small final-layer init reduces early random Q-value spikes
        if self.dueling:
            nn.init.orthogonal_(self.value_head.weight, gain=0.1)
            nn.init.orthogonal_(self.adv_head.weight, gain=0.1)
        else:
            nn.init.orthogonal_(self.q_head.weight, gain=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        if not self.dueling:
            return self.q_head(h)
        v = self.value_head(h)
        a = self.adv_head(h)
        return v + (a - a.mean(dim=-1, keepdim=True))


def masked_softmax(
    q_values: np.ndarray,
    legal_mask: np.ndarray,
    temperature: float = 1.0,
) -> np.ndarray:
    """Numerically stable Softmax over legal actions only."""
    t = max(float(temperature), 1e-6)
    scaled = np.where(legal_mask, np.asarray(q_values, dtype=np.float64) / t, -np.inf)
    max_val = np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.where(legal_mask, np.exp(scaled - max_val), 0.0)
    denom = np.sum(exp_vals, axis=-1, keepdims=True)
    return exp_vals / np.maximum(denom, 1e-12)


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)
