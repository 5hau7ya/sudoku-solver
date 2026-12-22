import argparse
import sys
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from models.cnn import CNN
from models.deq import DEQ
from models.transformer import Transformer
from scripts.metrics import compute_metrics, decode


MODELS = {"cnn": CNN, "transformer": Transformer, "deq": DEQ}
CHECKPOINTS = ROOT / "checkpoints"
SEED = 42


def load_split(name, device):
    data = torch.load(ROOT / "processed data" / f"{name}.pt", weights_only=True)
    return data["puzzle"].to(device), data["solution"].to(device)


def blank_loss(logits, puzzle, solution):
    blank = puzzle == 0
    return F.cross_entropy(logits[blank], solution[blank] - 1)


def solver_means(batches):
    return {
        key: torch.cat([batch[key] for batch in batches]).float().mean().item()
        for key in batches[0]
    }


def train_epoch(model, data, optimizer, batch_size):
    model.train()
    puzzles, solutions = data
    order = torch.randperm(len(puzzles), device=puzzles.device)
    total_loss = 0
    forward, backward = [], []

    for indices in order.split(batch_size):
        puzzle, solution = puzzles[indices], solutions[indices]
        optimizer.zero_grad(set_to_none=True)
        loss = blank_loss(model(puzzle), puzzle, solution)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

        total_loss += loss.detach() * (puzzle == 0).sum()
        if isinstance(model, DEQ):
            forward.append(model.forward_stats)
            backward.append(model.backward_stats)

    stats = {"train_loss": (total_loss / (puzzles == 0).sum()).item()}
    if forward:
        stats["train_forward"] = solver_means(forward)
        stats["train_backward"] = solver_means(backward)
    return stats


@torch.inference_mode()
def validate(model, data, batch_size):
    model.eval()
    puzzles, solutions = data
    outputs, forward = [], []
    for batch in puzzles.split(batch_size):
        outputs.append(model(batch))
        if isinstance(model, DEQ):
            forward.append(model.forward_stats)

    logits = torch.cat(outputs)
    stats = compute_metrics(puzzles, decode(puzzles, logits), solutions)
    stats["val_loss"] = blank_loss(logits, puzzles, solutions).item()
    if forward:
        stats["val_forward"] = solver_means(forward)
    return stats


def train(name, train_data, val_data, args):
    torch.manual_seed(SEED)
    model = MODELS[name]().to(args.device)
    lr = 1e-4 if name == "deq" else 1e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    batch_size = 64
    latest = CHECKPOINTS / f"{name}_last.pt"
    history = []
    best = (-1.0, -1.0)

    if args.resume and (latest.exists() or args.model != "all"):
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history, best = saved["history"], saved["best_score"]
        batch_size = saved["batch_size"]
    if args.lr is not None:
        optimizer.param_groups[0]["lr"] = args.lr
    if args.batch_size is not None:
        batch_size = args.batch_size

    if len(history) >= args.epochs:
        print(f"{name} already completed {len(history)} epochs")
        return

    for epoch in range(len(history) + 1, args.epochs + 1):
        # Reset before shuffling so all models see the same order, even after a restart.
        torch.manual_seed(SEED + epoch)
        start = perf_counter()
        stats = train_epoch(model, train_data, optimizer, batch_size)
        stats["train_seconds"] = perf_counter() - start
        stats.update(validate(model, val_data, batch_size))
        history.append(stats)

        score = (stats["solve_rate"], stats["blank_accuracy"])
        checkpoint = {
            "model": name,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_score": max(best, score),
            "history": history,
            "batch_size": batch_size,
            "device": args.device,
            "seed": SEED,
        }
        torch.save(checkpoint, latest)
        if score > best:
            best = score
            torch.save(checkpoint, CHECKPOINTS / f"{name}.pt")

        print(f"{name} {epoch}/{args.epochs} | train {stats['train_loss']:.4f} | "
              f"val {stats['val_loss']:.4f} | solved {score[0]:.2%} | "
              f"blank accuracy {score[1]:.2%} | {stats['train_seconds']:.1f}s", flush=True)
        if name == "deq":
            print(f"DEQ convergence | validation {stats['val_forward']['converged']:.2%} | "
                  f"training backward {stats['train_backward']['converged']:.2%}", flush=True)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.backends.mps.is_available():
        device = "mps"
    parser = argparse.ArgumentParser(description="Train the Sudoku models locally.")
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--epochs", type=int, default=2, help="Total epochs per model")
    parser.add_argument("--batch-size", type=int, help="Puzzles per batch (default 64)")
    parser.add_argument("--lr", type=float, help="Override learning rate (CNN/Transformer 0.001, DEQ 0.0001)")
    parser.add_argument("--device", default=device)
    parser.add_argument("--resume", action="store_true", help="Continue from the last epoch")
    args = parser.parse_args()

    CHECKPOINTS.mkdir(exist_ok=True)
    train_data = load_split("train", args.device)
    val_data = load_split("val", args.device)
    for name in MODELS if args.model == "all" else [args.model]:
        train(name, train_data, val_data, args)


if __name__ == "__main__":
    main()
