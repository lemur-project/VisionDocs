"""
projection_model.py
---------------------
Shared projection head f_theta: R^d -> R^d' (shallow MLP), plus a
task-specific linear classifier attached on top during training. This
retains the TriScore projection architecture for WACVW 2027, Sec. 3.2.

After training, the classifier is discarded and `ProjectionHead` alone is
used to compute the shared embeddings h_i = f_theta(z_i) for kNN
classification and piece retrieval (Eq. 6/7 in the paper).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ProjectionHead(nn.Module):
    """Shallow MLP projecting heterogeneous, L2-normalized & zero-padded
    encoder embeddings into a common latent space of dimensionality
    `proj_dim` (TriScore's MLP-256 / MLP-512 / MLP-1024 configurations)."""

    def __init__(self, input_dim: int, proj_dim: int = 512,
                 hidden_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        hidden_dim = hidden_dim or proj_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )
        self.proj_dim = proj_dim

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class MultimodalProjectionModel(nn.Module):
    """Projection head + task-specific linear classifier (Eq. 4-5).

    Call `.project(z)` to get h_i (used after training, classifier
    discarded). Call `.forward(z)` during training to get logits.
    """

    def __init__(self, input_dim: int, num_classes: int,
                 proj_dim: int = 512, hidden_dim: int | None = None,
                 dropout: float = 0.1):
        super().__init__()
        self.projection = ProjectionHead(input_dim, proj_dim, hidden_dim, dropout)
        self.classifier = nn.Linear(proj_dim, num_classes)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        return self.projection(z)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.project(z)
        return self.classifier(h)
