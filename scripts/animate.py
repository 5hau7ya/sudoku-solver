import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from evaluate import GROUPS, NAMES, fill_next, load_groups, load_model
from train import ROOT, load

BLACK, BLUE, RED = "#191919", "#257de0", "#d62f30"

@torch.no_grad()
def record_fill(name, puzzles):
    model = load_model(name)
    boards = [puzzles]
    while (boards[-1] == 0).any():
        boards.append(fill_next(model, boards[-1]))
    return torch.stack(boards, 1).cpu()

def write_digit(axis, cell, digit, color):
    axis.text(cell % 9 + 0.5, cell // 9 + 0.55, str(digit), color=color, fontsize=15, ha="center", va="center")

def draw_empty_board(axis, puzzle):
    axis.set(xlim=(-0.05, 9.05), ylim=(9.05, -0.05), aspect="equal")
    axis.axis("off")
    for line in range(10):
        width = 2 if line % 3 == 0 else 0.5
        axis.plot([line, line], [0, 9], color=BLACK, linewidth=width)
        axis.plot([0, 9], [line, line], color=BLACK, linewidth=width)
    for cell, digit in enumerate(puzzle):
        if digit > 0:
            write_digit(axis, cell, digit, BLACK)

def animate(fills, solution, path):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    puzzle = next(iter(fills.values()))[0].tolist()
    blanks = puzzle.count(0)
    wrong = dict.fromkeys(fills, 0)
    for axis, name in zip(axes, fills):
        draw_empty_board(axis, puzzle)
        axis.set_title(NAMES[name])
    figure.tight_layout()

    def fill_step(step):
        # The extra frames at the end hold the finished boards on screen.
        if step == 0 or step > blanks:
            return
        for axis, (name, boards) in zip(axes, fills.items()):
            cell = (boards[step] != boards[step - 1]).nonzero().item()
            digit = boards[step][cell].item()
            right = digit == solution[cell]
            wrong[name] += not right
            write_digit(axis, cell, digit, BLUE if right else RED)
            axis.set_title(f"{NAMES[name]}: {step - wrong[name]} right, {wrong[name]} wrong")

    animation = FuncAnimation(figure, fill_step, frames=blanks + 16, init_func=lambda: None)
    animation.save(path, writer=PillowWriter(fps=5), dpi=80)
    plt.close(figure)

def main():
    puzzles, solutions = load("test")
    groups = load_groups("test")
    first = [(groups == i).nonzero()[0].item() for i in range(len(GROUPS))]
    fills = {name: record_fill(name, puzzles[first].long()) for name in NAMES}
    for i, group in enumerate(GROUPS):
        path = ROOT / "results" / f"boards_{group.replace(' ', '_')}.gif"
        animate({name: boards[i] for name, boards in fills.items()}, solutions[first[i]].tolist(), path)
        print(path.name)

if __name__ == "__main__":
    main()
