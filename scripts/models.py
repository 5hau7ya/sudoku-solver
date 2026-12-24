import torch
import torch.nn.functional as F
from torch import nn

class MLP(nn.Module):
    def __init__(self, width=355):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(81 * 10, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 81 * 9),
        )

    def forward(self, puzzles):
        board = F.one_hot(puzzles, 10).float().flatten(1)
        return self.layers(board).view(-1, 81, 9)

class BoardEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.digit = nn.Embedding(10, width)
        self.row = nn.Embedding(9, width)
        self.column = nn.Embedding(9, width)
        self.box = nn.Embedding(9, width)

    def forward(self, puzzles):
        cell = torch.arange(81, device=puzzles.device)
        row, column = cell // 9, cell % 9
        box = row // 3 * 3 + column // 3
        return self.digit(puzzles) + self.row(row) + self.column(column) + self.box(box)

class Block(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, cells):
        x = self.attention_norm(cells)
        cells = cells + self.attention(x, x, x, need_weights=False)[0]
        return cells + self.feedforward(cells)

class Attention(nn.Module):
    def __init__(self, width=128, blocks=4):
        super().__init__()
        self.embedding = BoardEmbedding(width)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(blocks)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 9))

    def forward(self, puzzles):
        return self.output(self.blocks(self.embedding(puzzles)))

def fixed_point(step, current, tolerance=1e-3, max_steps=40):
    for steps in range(1, max_steps + 1):
        # Averaging with the previous step stops the solver from overshooting back and forth.
        previous, current = current, (current + step(current)) / 2
        change = ((current - previous).norm() / current.norm()).item()
        if change < tolerance:
            break
    return current, steps, change

class DEQ(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.embedding = BoardEmbedding(width)
        self.block = Block(width)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, 9)

    def step(self, cells, board):
        return self.norm(self.block(cells + board))

    def forward(self, puzzles):
        board = self.embedding(puzzles)
        with torch.no_grad():
            cells, self.steps, self.change = fixed_point(lambda cells: self.step(cells, board), torch.zeros_like(board))
        if not self.training:
            return self.output(cells)

        # Only this last step is recorded. The hook turns its gradient into the
        # gradient of the whole fixed point, which is itself a fixed point.
        cells.requires_grad_()
        settled = self.step(cells, board)

        def implicit_gradient(gradient):
            hook.remove()
            return fixed_point(
                lambda g: gradient + torch.autograd.grad(settled, cells, g, retain_graph=True)[0], gradient
            )[0]

        hook = settled.register_hook(implicit_gradient)
        return self.output(settled)

MODELS = {"mlp": MLP, "attention": Attention, "deq": DEQ}
