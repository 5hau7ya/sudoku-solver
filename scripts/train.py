import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models import DEQ, MODELS

ROOT = Path(__file__).parent.parent
EPOCHS = 10
BATCH_SIZE = 512
DEVICE = torch.accelerator.current_accelerator()
LEARNING_RATES = {"mlp": 2e-3, "attention": 4e-3, "deq": 5e-4}
MAX_GRADIENT = 1.0

def load(split):
    data = np.load(ROOT / "data" / f"{split}.npz")
    return torch.tensor(data["puzzles"], device=DEVICE), torch.tensor(data["solutions"], device=DEVICE)

def train_epoch(model, optimizer, schedule, puzzles, solutions):
    model.train()
    total_loss = 0
    batches = torch.randperm(len(puzzles), device=DEVICE).split(BATCH_SIZE)
    for batch in batches:
        puzzle, solution = puzzles[batch].long(), solutions[batch].long()
        # Solving one cell at a time means working on fuller and fuller boards, so half the
        # boards get a random share of their blanks filled in.
        share = 2 * torch.rand(len(puzzle), 1, device=DEVICE) - 1
        puzzle = torch.where(torch.rand(puzzle.shape, device=DEVICE) < share, solution, puzzle)
        # Digits 1-9 become classes 0-8. Clues are marked -1 so the loss skips them.
        target = torch.where(puzzle == 0, solution - 1, -1)
        loss = F.cross_entropy(model(puzzle).flatten(0, 1), target.flatten(), ignore_index=-1)
        total_loss += loss.detach()
        if isinstance(model, DEQ):
            loss = loss + model.instability
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRADIENT, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
    return total_loss.item() / len(batches)

@torch.no_grad()
def validate(model, puzzles, solutions):
    model.eval()
    right = blanks = solved = 0
    for puzzle, solution in zip(puzzles.long().split(1000), solutions.long().split(1000)):
        blank = puzzle == 0
        correct = (model(puzzle).argmax(-1) + 1 == solution) | ~blank
        right += (correct & blank).sum().item()
        blanks += blank.sum().item()
        solved += correct.all(1).sum().item()
    return right / blanks, solved / len(puzzles)

def main(name):
    torch.manual_seed(0)
    train_puzzles, train_solutions = load("train")
    val_puzzles, val_solutions = load("val")
    data_memory = torch.accelerator.memory_allocated()
    torch.accelerator.reset_peak_memory_stats()

    model = MODELS[name]().to(DEVICE)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{name}: {parameters:,} parameters")

    learning_rate = LEARNING_RATES[name]
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    steps = EPOCHS * math.ceil(len(train_puzzles) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rate, total_steps=steps)

    (ROOT / "checkpoints").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    seconds = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        torch.accelerator.synchronize()
        start = time.perf_counter()
        loss = train_epoch(model, optimizer, schedule, train_puzzles, train_solutions)
        torch.accelerator.synchronize()
        seconds += time.perf_counter() - start

        accuracy, solved = validate(model, val_puzzles, val_solutions)
        history.append({"epoch": epoch, "seconds": seconds, "loss": loss, "accuracy": accuracy, "solved": solved})
        print(f"epoch {epoch:2}  {seconds:6.1f}s  loss {loss:.4f}  cells {accuracy:.2%}  solved {solved:.2%}")
        if name == "deq":
            history[-1].update(steps=model.steps, change=model.change)
            print(f"          {model.steps} steps, the last one changed the cells by {model.change:.2%}")

        torch.save(model.state_dict(), ROOT / "checkpoints" / f"{name}.pt")
        results = {
            "parameters": parameters,
            "learning_rate": learning_rate,
            "memory_mb": (torch.accelerator.max_memory_allocated() - data_memory) / 1e6,
            "history": history,
        }
        (ROOT / "results" / f"{name}_training.json").write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main(sys.argv[1])
