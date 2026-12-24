import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from models import MODELS

ROOT = Path(__file__).parent.parent
EPOCHS = 10
BATCH_SIZE = 512
LEARNING_RATES = {"mlp": 2e-3, "attention": 8e-3}

def load(split):
    data = np.load(ROOT / "data" / f"{split}.npz")
    return torch.tensor(data["puzzles"], device="mps"), torch.tensor(data["solutions"], device="mps")

def train_epoch(model, optimizer, schedule, puzzles, solutions):
    model.train()
    total_loss = memory = 0
    batches = torch.randperm(len(puzzles), device="mps").split(BATCH_SIZE)
    for batch in batches:
        puzzle, solution = puzzles[batch].long(), solutions[batch].long()
        # Digits 1-9 become classes 0-8. Clues are marked -1 so the loss skips them.
        target = torch.where(puzzle == 0, solution - 1, -1)
        loss = F.cross_entropy(model(puzzle).flatten(0, 1), target.flatten(), ignore_index=-1)
        memory = max(memory, torch.mps.current_allocated_memory())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        total_loss += loss.detach()
    return total_loss.item() / len(batches), memory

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

def main():
    name = sys.argv[1]
    torch.manual_seed(0)
    train_puzzles, train_solutions = load("train")
    val_puzzles, val_solutions = load("val")
    data_memory = torch.mps.current_allocated_memory()

    model = MODELS[name]().to("mps")
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{name}: {parameters:,} parameters")

    learning_rate = LEARNING_RATES[name]
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    steps = EPOCHS * math.ceil(len(train_puzzles) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rate, total_steps=steps)

    seconds = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        torch.mps.synchronize()
        start = time.perf_counter()
        loss, memory = train_epoch(model, optimizer, schedule, train_puzzles, train_solutions)
        torch.mps.synchronize()
        seconds += time.perf_counter() - start

        accuracy, solved = validate(model, val_puzzles, val_solutions)
        history.append({"epoch": epoch, "seconds": seconds, "loss": loss, "accuracy": accuracy, "solved": solved})
        print(f"epoch {epoch:2}  {seconds:6.1f}s  loss {loss:.4f}  cells {accuracy:.2%}  solved {solved:.2%}")
        if name == "deq":
            history[-1].update(steps=model.steps, change=model.change)
            print(f"          settled to within {model.change:.1e} in {model.steps} steps")

    (ROOT / "checkpoints").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / "checkpoints" / f"{name}.pt")
    results = {
        "parameters": parameters,
        "learning_rate": learning_rate,
        "memory_mb": (memory - data_memory) / 1e6,
        "history": history,
    }
    (ROOT / "results" / f"{name}_training.json").write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
