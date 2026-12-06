"""
Tier-1 Lightweight 1D Autoencoder (PyTorch) for 100 Hz Nominal Monitoring.
Trained unsupervised exclusively on healthy 100 Hz windows.
"""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Tier1Autoencoder(nn.Module):
    """Compact 1D Convolutional/Linear Autoencoder for 25-sample (100 Hz) windows."""

    def __init__(self, input_dim: int = 25, hidden_dim: int = 12, latent_dim: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.squeeze(1)
        z = self.encoder(x)
        return self.decoder(z)


def train_tier1_ae(
    t1_healthy: np.ndarray,
    input_dim: int = 25,
    hidden_dim: int = 12,
    latent_dim: int = 4,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 0.003,
    seed: int = 42,
) -> Tier1Autoencoder:
    torch.manual_seed(seed)
    model = Tier1Autoencoder(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    dataset = TensorDataset(torch.from_numpy(t1_healthy).float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        for (bx,) in loader:
            optimizer.zero_grad()
            recon = model(bx)
            loss = criterion(recon, bx)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            print(f"[Tier1-AE] Epoch {ep+1:2d}/{epochs} | MSE: {total_loss / len(t1_healthy):.6f}")

    model.eval()
    return model


@torch.no_grad()
def compute_ae_errors(model: Tier1Autoencoder, t1_windows: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    errors = np.zeros(len(t1_windows), dtype=np.float32)
    x_tensor = torch.from_numpy(t1_windows).float()
    for i in range(0, len(t1_windows), batch_size):
        bx = x_tensor[i : i + batch_size]
        recon = model(bx)
        mse = torch.mean((bx - recon) ** 2, dim=1)
        errors[i : i + batch_size] = mse.numpy()
    return errors
