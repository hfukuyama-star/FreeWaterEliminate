"""Parameter-estimating deep neural networks (requires PyTorch).

Reproduces the DNN design of Section 2.3 of Ishida et al., MRM 2026:

* One fully connected regression network per parameter, taking all measured
  ASL signals (with and without DANTE) as input and returning one value.
* Grid-search-optimized architectures ``[n_hidden_layers, n_neurons]``:
  CBF [6, 64], CBVa [2, 256], ATT [5, 512], TTT [5, 512].
* Exponential linear unit (ELU) activation, mean-squared-error loss,
  Adam optimizer, Kaiming-He weight initialization.

Targets are normalized to [0, 1] by their ground-truth ranges before
training; :class:`TargetScaler` performs the mapping in both directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover - exercised only without torch
    raise ImportError(
        "mp_asl_dante.networks requires PyTorch. Install it with "
        "'pip install torch' (the kinetic model, simulation and "
        "least-squares fitting modules work without it)."
    ) from exc

__all__ = ["ARCHITECTURES", "TARGET_RANGES", "TargetScaler", "ParameterDNN", "build_dnn"]

# [n_hidden_layers, n_neurons] per estimated parameter (paper Section 2.3).
ARCHITECTURES: Dict[str, Tuple[int, int]] = {
    "cbf": (6, 64),
    "cbva": (2, 256),
    "att": (5, 512),
    "ttt": (5, 512),
}

# Ranges used to normalize regression targets to [0, 1]
# (CBF mL/100 g/min, CBVa mL/100 g, ATT/TTT s).
TARGET_RANGES: Dict[str, Tuple[float, float]] = {
    "cbf": (0.0, 150.0),
    "cbva": (0.2, 4.0),
    "att": (0.2, 3.0),
    "ttt": (0.2, 6.0),
}


@dataclass(frozen=True)
class TargetScaler:
    """Linear mapping between physical units and the [0, 1] training scale."""

    low: float
    high: float

    @classmethod
    def for_parameter(cls, name: str) -> "TargetScaler":
        low, high = TARGET_RANGES[name]
        return cls(low, high)

    def normalize(self, x):
        return (x - self.low) / (self.high - self.low)

    def denormalize(self, y):
        return y * (self.high - self.low) + self.low


class ParameterDNN(nn.Module):
    """Fully connected regression network for one hemodynamic parameter."""

    def __init__(self, n_inputs: int, n_hidden_layers: int, n_neurons: int):
        super().__init__()
        layers = []
        width = n_inputs
        for _ in range(n_hidden_layers):
            layers.append(nn.Linear(width, n_neurons))
            layers.append(nn.ELU())
            width = n_neurons
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # Kaiming-He initialization (He et al. 2015), as used in the paper.
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_dnn(parameter: str, n_inputs: int = 9) -> ParameterDNN:
    """Build the paper's DNN for ``parameter`` in (cbf|cbva|att|ttt)."""
    n_hidden_layers, n_neurons = ARCHITECTURES[parameter]
    return ParameterDNN(n_inputs, n_hidden_layers, n_neurons)
