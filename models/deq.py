import torch
import torch.nn as nn
import torch.nn.functional as F


class DEQ(nn.Module):
    def __init__(self, channels=64, max_iter=30, tol=1e-4):
        super().__init__()
        if max_iter < 1:
            raise ValueError("max_iter must be positive")
        self.max_iter = max_iter
        self.tol = tol
        self.stem = nn.Sequential(
            nn.Conv2d(10, channels, 3, padding=1, bias=False),
            nn.GroupNorm(1, channels),
        )
        self.block = nn.Sequential(
            nn.Conv2d(channels, 4 * channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(4 * channels, channels, 3, padding=1),
        )
        self.head = nn.Conv2d(channels, 9, kernel_size=1)

    def update(self, z, x):
        return torch.tanh(self.block(z) + x)

    @torch.no_grad()
    def solve(self, fn, first):
        """Start at the first iterate and check the residual at the returned state."""
        z = first
        iterations = torch.ones(len(z), dtype=torch.long, device=z.device)

        for step in range(1, self.max_iter + 1):
            next_z = fn(z)
            change = (next_z - z).flatten(1).norm(dim=1)
            residual = change / z.flatten(1).norm(dim=1).clamp_min(1e-8)
            converged = residual <= self.tol
            if converged.all() or step == self.max_iter:
                break
            z = torch.where(converged[:, None, None, None], z, next_z)
            iterations += ~converged

        return z, {"iterations": iterations, "residual": residual, "converged": converged}

    def forward(self, puzzle):
        """Return digit logits [B, row, column, digit] for integer Sudoku boards."""
        x = F.one_hot(puzzle, num_classes=10).to(self.stem[0].weight.dtype)
        x = self.stem(x.permute(0, 3, 1, 2))
        with torch.no_grad():
            first = self.update(torch.zeros_like(x), x)
            z, self.forward_stats = self.solve(lambda state: self.update(state, x), first)
        self.backward_stats = None

        if torch.is_grad_enabled():
            z = self.implicit_state(z, x)

        return self.head(z).permute(0, 2, 3, 1)

    def implicit_state(self, z, x):
        """Keep the solved value but differentiate through one update at equilibrium."""
        z.requires_grad_()
        f = self.update(z, x)
        state = z.detach() + (f - f.detach())

        def backward(grad):
            # Solve v = grad + J^T v without constructing the full Jacobian.
            def adjoint(v):
                jtv = torch.autograd.grad(f, z, v, retain_graph=True)[0]
                return grad + jtv

            v, self.backward_stats = self.solve(adjoint, grad)
            return v

        state.register_hook(backward)
        return state
