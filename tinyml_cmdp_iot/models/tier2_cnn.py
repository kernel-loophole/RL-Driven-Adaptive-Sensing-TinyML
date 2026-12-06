"""
Tier-2 Deep 1D-CNN Classifier (PyTorch) for 4,000 Hz High-Fidelity Fault Confirmation.
Trained with class-weighted CrossEntropyLoss for severe industrial class imbalance.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Tier2CNN(nn.Module):
    """Lightweight 1D-CNN operating on 1,000-sample (4,000 Hz) vibration windows."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        h = self.features(x)
        return self.classifier(h)


def train_tier2_cnn(
    t2_windows: np.ndarray,
    labels: np.ndarray,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 0.0015,
    fault_weight: float = 100.0,
    seed: int = 42,
) -> Tier2CNN:
    torch.manual_seed(seed)
    model = Tier2CNN()
    weights = torch.tensor([1.0, float(fault_weight)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    dataset = TensorDataset(torch.from_numpy(t2_windows).float(), torch.from_numpy(labels).long())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            probs = predict_fault_probs(model, t2_windows)
            preds = (probs >= 0.5).astype(np.int64)
            recall = float((preds[labels == 1] == 1).mean() * 100.0) if (labels == 1).any() else 0.0
            print(f"[Tier2-CNN] Epoch {ep+1:2d}/{epochs} | Loss: {total_loss / len(t2_windows):.4f} | Fault Recall: {recall:.1f}%")

    model.eval()
    return model


@torch.no_grad()
def predict_fault_probs(model: Tier2CNN, t2_windows: np.ndarray, batch_size: int = 256) -> np.ndarray:
    model.eval()
    probs = np.zeros(len(t2_windows), dtype=np.float32)
    x_tensor = torch.from_numpy(t2_windows).float()
    for i in range(0, len(t2_windows), batch_size):
        bx = x_tensor[i : i + batch_size]
        logits = model(bx)
        p = torch.softmax(logits, dim=1)[:, 1]
        probs[i : i + batch_size] = p.numpy()
    return probs
