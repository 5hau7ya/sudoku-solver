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

def fixed_point(step, current, tolerance, max_steps):
    for steps in range(1, max_steps + 1):
        previous, current = current, step(current)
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
        # Training can stop early. When solving, the last boards need many more steps.
        tolerance, max_steps = (0.01, 40) if self.training else (0.001, 120)
        with torch.no_grad():
            cells, self.steps, self.change = fixed_point(
                lambda cells: self.step(cells, board), torch.zeros_like(board), tolerance, max_steps
            )
        if not self.training:
            return self.output(cells)

        # Only this last step is recorded. The hook carries its gradient back through a few
        # more steps. Solving for the exact gradient takes many more, and that can blow up.
        cells.requires_grad_()
        last_step = self.step(cells, board)
        settled = last_step.clone()
        settled.register_hook(lambda gradient: fixed_point(
            lambda g: gradient + torch.autograd.grad(last_step, cells, g, retain_graph=True)[0], gradient, 0.01, 8
        )[0])

        # Nudge each board a little further the way it is moving. If a step magnifies the nudge,
        # the board never settles, so training penalises anything above 0.9.
        movement = (last_step - cells).detach()
        nudge = 0.01 * movement * cells.detach().norm(dim=(1, 2), keepdim=True) / movement.norm(dim=(1, 2), keepdim=True)
        nudged_step = self.step(cells.detach() + nudge, board)
        magnified = (nudged_step - last_step).norm(dim=(1, 2)) / nudge.norm(dim=(1, 2))
        self.instability = F.relu(magnified - 0.9).mean()
        return self.output(settled)

MODELS = {"mlp": MLP, "attention": Attention, "deq": DEQ}
