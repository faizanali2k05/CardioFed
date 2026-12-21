"""
CardioFed - Tabular Attention-ResNet
====================================
A custom deep learning architecture for tabular clinical data:
  1. Linear projection with BatchNorm + Dropout
  2. Self-attention gating module for dynamic feature weighting
  3. Two residual dense blocks (128 → 64, GELU activation)
  4. Sigmoid output for binary heart disease classification
"""

import torch
import torch.nn as nn


class SelfAttentionGate(nn.Module):
    """Attention mechanism that dynamically weights input features."""

    def __init__(self, dim: int):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.scale = dim ** 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, dim)
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Compute attention weights (self-attention on feature dimension)
        attn_scores = (q * k) / self.scale  # element-wise for 1D
        attn_weights = torch.sigmoid(attn_scores)
        return v * attn_weights


class ResidualBlock(nn.Module):
    """Dense residual block with GELU activation."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.GELU(),
        )
        # Projection for residual connection if dimensions differ
        self.shortcut = (nn.Linear(in_dim, out_dim)
                         if in_dim != out_dim else nn.Identity())
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.block(x)
        return self.dropout(out + residual)


class TabularAttentionResNet(nn.Module):
    """
    Full Tabular Attention-ResNet architecture.

    Args:
        n_features: Number of input features (11 for heart disease dataset)
        projection_dim: Dimension of initial projection (default: 128)
        dropout: Dropout probability (default: 0.2)
    """

    def __init__(self, n_features: int = 11, projection_dim: int = 128,
                 dropout: float = 0.2):
        super().__init__()

        # Stage 1: Linear projection with BatchNorm + Dropout
        self.projection = nn.Sequential(
            nn.Linear(n_features, projection_dim),
            nn.BatchNorm1d(projection_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Stage 2: Self-attention gating
        self.attention = SelfAttentionGate(projection_dim)

        # Stage 3: Two residual dense blocks (128 → 64)
        self.res_block1 = ResidualBlock(projection_dim, 128, dropout)
        self.res_block2 = ResidualBlock(128, 64, dropout)

        # Stage 4: Output head
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)
        x = self.attention(x)
        x = self.res_block1(x)
        x = self.res_block2(x)
        logits = self.classifier(x)
        return logits  # Raw logits; apply sigmoid externally for inference

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return calibrated probability."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            return torch.sigmoid(logits).squeeze(-1)


def get_model(n_features: int = 11) -> TabularAttentionResNet:
    """Factory function to create model with default config."""
    return TabularAttentionResNet(n_features=n_features)


if __name__ == "__main__":
    model = get_model(n_features=11)
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable:,}")

    # Test forward pass
    dummy = torch.randn(32, 11)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # (32, 1)
