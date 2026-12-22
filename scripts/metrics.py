import torch


def decode(puzzle, logits):
    """Turn [B, 9, 9, 9] scores into completed boards, keeping the clues."""
    digits = logits.argmax(dim=-1) + 1
    return torch.where(puzzle == 0, digits, puzzle)


def count_violations(groups):
    """Count invalid groups per board, given nine rows, columns or boxes."""
    digits = torch.arange(1, 10, device=groups.device)
    valid = (groups.sort(dim=-1).values == digits).all(dim=-1)
    return (~valid).sum(dim=-1)


def compute_metrics(puzzle, prediction, solution):
    """Score a batch of [B, 9, 9] boards. Rates are fractions from 0 to 1."""
    blank = puzzle == 0
    correct = prediction == solution
    clues_kept = (blank | (prediction == puzzle)).all(dim=(1, 2))

    # Group the three rows and three columns of each box together.
    boxes = prediction.reshape(-1, 3, 3, 3, 3).transpose(2, 3).reshape(-1, 9, 9)
    bad_rows = count_violations(prediction)
    bad_columns = count_violations(prediction.transpose(1, 2))
    bad_boxes = count_violations(boxes)
    solved = clues_kept & (bad_rows + bad_columns + bad_boxes == 0)

    return {
        "solve_rate": solved.float().mean().item(),
        "blank_accuracy": correct[blank].float().mean().item(),
        "exact_match": correct.all(dim=(1, 2)).float().mean().item(),
        "invalid_rows": bad_rows.float().mean().item(),
        "invalid_columns": bad_columns.float().mean().item(),
        "invalid_boxes": bad_boxes.float().mean().item(),
    }
