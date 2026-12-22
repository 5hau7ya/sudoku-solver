import csv
import random
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "raw data" / "sudoku-3m.csv"
OUTPUT = ROOT / "processed data"
SAMPLE_SIZE = 10_000
SEED = 42


def valid_solution(solution):
    if len(solution) != 81:
        return False

    digits = set("123456789")
    rows = [solution[i:i + 9] for i in range(0, 81, 9)]
    if any(set(row) != digits for row in rows):
        return False
    if any(set(column) != digits for column in zip(*rows)):
        return False

    for i in range(0, 9, 3):
        for j in range(0, 9, 3):
            box = "".join(row[j:j + 3] for row in rows[i:i + 3])
            if set(box) != digits:
                return False
    return True


def read_puzzles(path, size):
    puzzles = []
    seen = set()
    with path.open() as file:
        for row in csv.DictReader(file):
            puzzle = row["puzzle"].replace(".", "0")
            solution = row["solution"]
            if puzzle in seen or len(puzzle) != 81:
                continue
            if 81 - puzzle.count("0") != int(row["clues"]):
                continue
            if any(p != "0" and p != s for p, s in zip(puzzle, solution)):
                continue
            if not valid_solution(solution):
                continue

            seen.add(puzzle)
            row["puzzle"] = puzzle
            puzzles.append(row)
            if len(puzzles) == size:
                break
    return puzzles


def save_split(rows, name):
    data = {}
    for key in ("puzzle", "solution"):
        boards = [list(map(int, row[key])) for row in rows]
        data[key] = torch.tensor(boards, dtype=torch.long).reshape(-1, 9, 9)

    data["id"] = torch.tensor([int(row["id"]) for row in rows])
    data["clues"] = torch.tensor([int(row["clues"]) for row in rows])
    data["difficulty"] = torch.tensor([float(row["difficulty"]) for row in rows])
    torch.save(data, OUTPUT / f"{name}.pt")
    print(f"{name}: {len(rows):,} puzzles")


def main():
    rows = read_puzzles(RAW_FILE, SAMPLE_SIZE)
    random.Random(SEED).shuffle(rows)
    train_end = int(0.8 * len(rows))
    val_end = int(0.9 * len(rows))

    OUTPUT.mkdir(exist_ok=True)
    save_split(rows[:train_end], "train")
    save_split(rows[train_end:val_end], "val")
    save_split(rows[val_end:], "test")


if __name__ == "__main__":
    main()
