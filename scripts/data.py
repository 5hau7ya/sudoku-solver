from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
SPLITS = {"train": 500_000, "val": 10_000, "test": 20_000}


def to_digits(boards):
    characters = np.frombuffer(boards.tobytes(), dtype=np.uint8).reshape(-1, 81)
    return np.where(characters == ord("."), 0, characters - ord("0"))


def main():
    rows = np.loadtxt(
        ROOT / "raw data" / "sudoku-3m.csv",
        delimiter=",",
        skiprows=1,
        usecols=(1, 2, 4),
        dtype=[("puzzle", "S81"), ("solution", "S81"), ("difficulty", "f4")],
    )
    order = np.random.default_rng(0).permutation(len(rows))

    (ROOT / "data").mkdir(exist_ok=True)
    start = 0
    for name, size in SPLITS.items():
        split = rows[order[start : start + size]]
        np.savez(
            ROOT / "data" / f"{name}.npz",
            puzzles=to_digits(split["puzzle"]),
            solutions=to_digits(split["solution"]),
            difficulty=split["difficulty"],
        )
        print(f"{name}: {size:,} puzzles")
        start += size


if __name__ == "__main__":
    main()
