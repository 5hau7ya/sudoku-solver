import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.relu(x + self.layers(x))


class CNN(nn.Module):
    def __init__(self, channels=64, num_blocks=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(10, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(ResidualBlock(channels) for _ in range(num_blocks)))
        self.head = nn.Conv2d(channels, 9, kernel_size=1)

    def forward(self, puzzle):
        """Map integer boards [B, 9, 9] to digit logits [B, row, column, digit]."""
        x = F.one_hot(puzzle, num_classes=10).float()
        x = x.permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.blocks(x)
        return self.head(x).permute(0, 2, 3, 1)
