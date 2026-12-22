import torch
import torch.nn as nn


class Transformer(nn.Module):
    def __init__(self, d_model=64, num_heads=4, num_layers=6, dropout=0.1):
        super().__init__()
        self.digit = nn.Embedding(10, d_model)
        self.row = nn.Parameter(torch.randn(9, 1, d_model))
        self.column = nn.Parameter(torch.randn(1, 9, d_model))

        layers = [
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        ]
        self.encoder = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 9)

    def forward(self, puzzle):
        """Map integer boards [B, 9, 9] to digit logits [B, row, column, digit]."""
        x = self.digit(puzzle) + self.row + self.column
        x = x.flatten(1, 2)
        x = self.encoder(x)
        logits = self.head(self.norm(x))
        return logits.reshape(puzzle.size(0), 9, 9, 9)
