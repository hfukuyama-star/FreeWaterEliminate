"""Training loop for the parameter-estimating DNNs (requires PyTorch).

Trains one network per parameter (CBF, CBVa, ATT, TTT) on simulated
MP-ASL_DANTE signals with MSE loss and the Adam optimizer, following
Section 2.3 of Ishida et al., MRM 2026.  The paper trained on 15.3 M
samples; :func:`train_all` defaults to a smaller dataset so it runs in
reasonable time, and the paper sizes are available as
``simulation.PAPER_N_TRAIN`` etc.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .networks import ARCHITECTURES, ParameterDNN, TargetScaler, build_dnn
from .simulation import ParameterRanges, TrainingSet, generate_dataset

__all__ = ["TrainingConfig", "train_dnn", "train_all", "save_models", "load_models"]


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 1024
    learning_rate: float = 1e-3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 0


def _loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_dnn(
    parameter: str,
    train_set: TrainingSet,
    valid_set: TrainingSet,
    config: TrainingConfig = TrainingConfig(),
    verbose: bool = True,
) -> ParameterDNN:
    """Train the DNN for one parameter; returns the best-validation model."""
    torch.manual_seed(config.seed)
    scaler = TargetScaler.for_parameter(parameter)
    model = build_dnn(parameter, n_inputs=train_set.signals.shape[1])
    model.to(config.device)

    train_loader = _loader(
        train_set.signals,
        scaler.normalize(train_set.targets(parameter)),
        config.batch_size,
        shuffle=True,
    )
    valid_loader = _loader(
        valid_set.signals,
        scaler.normalize(valid_set.targets(parameter)),
        config.batch_size,
        shuffle=False,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    for epoch in range(config.epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(config.device), yb.to(config.device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb, yb = xb.to(config.device), yb.to(config.device)
                total += criterion(model(xb), yb).item() * len(xb)
                count += len(xb)
        val_loss = total / max(count, 1)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(f"[{parameter}] epoch {epoch + 1}/{config.epochs} "
                  f"val MSE (normalized) = {val_loss:.3e}")

    model.load_state_dict(best_state)
    return model


def train_all(
    n_train: int = 1_000_000,
    n_valid: int = 50_000,
    parameters: Iterable[str] = ("cbf", "cbva", "att", "ttt"),
    ranges: ParameterRanges = ParameterRanges(),
    config: TrainingConfig = TrainingConfig(),
    rng: Optional[np.random.Generator] = None,
    verbose: bool = True,
) -> Dict[str, ParameterDNN]:
    """Generate simulated data and train the DNNs for all four parameters."""
    rng = np.random.default_rng(config.seed) if rng is None else rng
    if verbose:
        print(f"Generating {n_train} training / {n_valid} validation samples ...")
    train_set = generate_dataset(n_train, ranges=ranges, rng=rng)
    valid_set = generate_dataset(n_valid, ranges=ranges, rng=rng)
    return {
        p: train_dnn(p, train_set, valid_set, config, verbose) for p in parameters
    }


def save_models(models: Dict[str, ParameterDNN], directory) -> None:
    """Save each trained model as ``<directory>/dnn_<parameter>.pt``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        torch.save(model.state_dict(), directory / f"dnn_{name}.pt")


def load_models(
    directory,
    parameters: Iterable[str] = ("cbf", "cbva", "att", "ttt"),
    n_inputs: int = 9,
    device: str = "cpu",
) -> Dict[str, ParameterDNN]:
    """Load models saved with :func:`save_models`."""
    directory = Path(directory)
    models: Dict[str, ParameterDNN] = {}
    for name in parameters:
        model = build_dnn(name, n_inputs=n_inputs)
        state = torch.load(directory / f"dnn_{name}.pt", map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        models[name] = model
    return models
