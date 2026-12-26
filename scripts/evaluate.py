import json
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
from models import MODELS
from train import DEVICE, ROOT, load

NAMES = {"mlp": "Neural network", "attention": "Attention", "deq": "DEQ"}
COLORS = {"mlp": "#257de0", "attention": "#f47230", "deq": "#00b894"}
GROUPS = ["under 1", "1 to 2", "2 to 3", "3 and up"]

def load_model(name):
    model = MODELS[name]().to(DEVICE)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{name}.pt", map_location=DEVICE))
    return model.eval()

def load_groups(split):
    difficulty = np.load(ROOT / "data" / f"{split}.npz")["difficulty"]
    return torch.tensor(np.digitize(difficulty, [1, 2, 3]), device=DEVICE)

def fill_all(model, boards):
    return torch.where(boards == 0, model(boards).argmax(-1) + 1, boards)

def fill_next(model, boards):
    confidence, digit = model(boards).softmax(-1).max(-1)
    cell = confidence.masked_fill(boards > 0, -1).argmax(1, keepdim=True)
    # Boards that are already full keep the digit they have.
    current = boards.gather(1, cell)
    return boards.scatter(1, cell, torch.where(current == 0, digit.gather(1, cell) + 1, current))

def fill_one_by_one(model, boards):
    while (boards == 0).any():
        boards = fill_next(model, boards)
    return boards

def score(answers, puzzles, solutions, groups):
    blank = puzzles == 0
    right = answers == solutions

    def shares(rows):
        cells = (right & blank)[rows].sum() / blank[rows].sum()
        return {"cells": cells.item(), "solved": right[rows].all(1).float().mean().item()}

    return {"all": shares(groups >= 0)} | {name: shares(groups == i) for i, name in enumerate(GROUPS)}

def seconds_per_batch(model, batches):
    for batch in batches[:10]:
        model(batch)
    torch.accelerator.synchronize()
    start = time.perf_counter()
    for batch in batches:
        model(batch)
        torch.accelerator.synchronize()
    return (time.perf_counter() - start) / len(batches)

def share_settled(model, puzzles):
    board = model.embedding(puzzles)
    cells = torch.zeros_like(board)
    for _ in range(200):
        previous, cells = cells, model.step(cells, board)
    change = (cells - previous).flatten(1).norm(dim=1) / cells.flatten(1).norm(dim=1)
    return (change < 0.001).float().mean().item()

@torch.no_grad()
def evaluate(name, puzzles, solutions, groups):
    model = load_model(name)
    batches = puzzles.split(1000)
    result = {
        "ms_per_puzzle": 1000 * seconds_per_batch(model, puzzles[:200].split(1)),
        "puzzles_per_second": 1000 / seconds_per_batch(model, batches),
    }
    for method in (fill_all, fill_one_by_one):
        answers = torch.cat([method(model, batch) for batch in batches])
        result[method.__name__] = score(answers, puzzles, solutions, groups)
    if name == "deq":
        steps = []
        for batch in batches:
            model(batch)
            steps.append(model.steps)
        result["mean_steps"] = np.mean(steps)
        result["settled"] = np.mean([share_settled(model, batch) for batch in batches])
    return result

def clean(axis, title):
    axis.set_title(title, loc="left", fontsize=11)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0)

def plot_training(training):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for axis, key, title in zip(axes, ("accuracy", "solved"), ("Blank cells right", "Puzzles solved, all blanks at once")):
        for name, run in training.items():
            seconds = [epoch["seconds"] for epoch in run["history"]]
            share = [100 * epoch[key] for epoch in run["history"]]
            axis.plot(seconds, share, color=COLORS[name], linewidth=2, marker="o", markersize=4, label=NAMES[name])
        clean(axis, f"{title} (% of validation)")
        axis.set_xscale("log")
        axis.set_xticks([1, 10, 60, 600, 3600], ["1 s", "10 s", "1 min", "10 min", "1 h"])
        axis.minorticks_off()
        axis.set_xlabel("Training time")
        axis.set_ylim(0, 105)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(ROOT / "results" / "training.png", dpi=150)
    plt.close(figure)

def plot_accuracy(results):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    titles = {"fill_all": "All blanks at once", "fill_one_by_one": "One cell at a time"}
    for axis, (method, title) in zip(axes, titles.items()):
        for i, (name, result) in enumerate(results.items()):
            solved = [100 * result[method][group]["solved"] for group in GROUPS]
            bars = axis.bar(np.arange(4) + 0.27 * (i - 1), solved, 0.25, color=COLORS[name], label=NAMES[name])
            axis.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
        clean(axis, f"{title}: puzzles solved (%)")
        axis.set_xticks(range(4), GROUPS)
        axis.set_xlabel("Difficulty")
        axis.set_ylim(0, 105)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(ROOT / "results" / "accuracy.png", dpi=150)
    plt.close(figure)

def plot_cost(training, results):
    panels = {
        "Training time (minutes)": [run["history"][-1]["seconds"] / 60 for run in training.values()],
        "Training memory (MB)": [run["memory_mb"] for run in training.values()],
        "Time for one puzzle (ms)": [result["ms_per_puzzle"] for result in results.values()],
        "Puzzles per second, batches of 1,000": [result["puzzles_per_second"] for result in results.values()],
    }
    figure, axes = plt.subplots(2, 2, figsize=(11, 4.5), layout="constrained")
    for axis, (title, values) in zip(axes.flat, panels.items()):
        bars = axis.barh([NAMES[name] for name in results], values, 0.5, color=[COLORS[name] for name in results])
        axis.bar_label(bars, [f"{value:,.0f}" if value >= 100 else f"{value:.1f}" for value in values], padding=4)
        clean(axis, title)
        axis.spines["bottom"].set_visible(False)
        axis.set_xticks([])
        axis.invert_yaxis()
        axis.margins(x=0.15)
    figure.savefig(ROOT / "results" / "cost.png", dpi=150)
    plt.close(figure)

def write_summary(training, results):
    runs, tests = training.values(), results.values()
    rows = {
        "Parameters": [f"{run['parameters']:,}" for run in runs],
        "Training time (minutes)": [f"{run['history'][-1]['seconds'] / 60:.1f}" for run in runs],
        "Peak training memory (MB)": [f"{run['memory_mb']:,.0f}" for run in runs],
        "Blank cells right, all at once": [f"{test['fill_all']['all']['cells']:.2%}" for test in tests],
        "Puzzles solved, all at once": [f"{test['fill_all']['all']['solved']:.2%}" for test in tests],
        "Blank cells right, one at a time": [f"{test['fill_one_by_one']['all']['cells']:.2%}" for test in tests],
        "Puzzles solved, one at a time": [f"{test['fill_one_by_one']['all']['solved']:.2%}" for test in tests],
        "Time for one puzzle (ms)": [f"{test['ms_per_puzzle']:.2f}" for test in tests],
        "Puzzles per second, batches of 1,000": [f"{test['puzzles_per_second']:,.0f}" for test in tests],
    }
    lines = ["| | " + " | ".join(NAMES[name] for name in results) + " |", "|---|---|---|---|"]
    lines += [f"| {label} | " + " | ".join(values) + " |" for label, values in rows.items()]
    deq = results["deq"]
    lines += ["", f"The DEQ took {deq['mean_steps']:.1f} steps on average, and {deq['settled']:.2%} of boards settled."]
    (ROOT / "results" / "summary.md").write_text("\n".join(lines) + "\n")

def main():
    puzzles, solutions = (boards.long() for boards in load("test"))
    groups = load_groups("test")
    results = {}
    for name in MODELS:
        results[name] = evaluate(name, puzzles, solutions, groups)
        for method in ("fill_all", "fill_one_by_one"):
            share = results[name][method]["all"]
            print(f"{name:9}  {method:15}  cells {share['cells']:.2%}  solved {share['solved']:.2%}")
    (ROOT / "results" / "test.json").write_text(json.dumps(results, indent=2))

    training = {name: json.loads((ROOT / "results" / f"{name}_training.json").read_text()) for name in MODELS}
    plot_training(training)
    plot_accuracy(results)
    plot_cost(training, results)
    write_summary(training, results)

if __name__ == "__main__":
    main()
