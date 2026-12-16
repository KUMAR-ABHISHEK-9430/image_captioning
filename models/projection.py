from torch import nn


class VisualProjection(nn.Module):
    """(B, N, d_vis) -> (B, N, d_model): V' = V W_p + b_p."""

    def __init__(self, d_vis: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(d_vis, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, v):
        return self.drop(self.proj(v))
