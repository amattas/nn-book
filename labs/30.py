"""30. Count proposed moves, including those the search discards."""
import numpy as np


def solve(width, look_ahead=False):
    paths = np.array([[2]])
    work = 0
    kept = []
    for turn in range(1, 4):
        x = paths[:, -1]
        moves = np.column_stack((x + 3, 2 * x)).ravel()
        work += moves.size
        candidates = np.column_stack((np.repeat(paths, 2, axis=0), moves))
        score = np.abs(14 - moves)
        if look_ahead and turn == 2:
            # The last move must add three to 11 or double 7.
            score = np.where((moves == 11) | (moves == 7), 0, score + 1)
        paths = candidates[np.argsort(score, kind="stable")[:width]]
        kept.append(paths[:, -1].tolist())
    return paths[0].tolist(), work, kept


for width, hint, expected, cost, middle in [
    (1, False, [2, 5, 10, 13], 6, [10]),
    (2, False, [2, 5, 10, 13], 10, [10, 8]),
    (4, False, [2, 4, 7, 14], 14, [10, 8, 8, 7]),
    (2, True, [2, 4, 7, 14], 10, [7, 10]),
]:
    path, work, kept = solve(width, hint)
    assert path == expected and work == cost and kept[1] == middle
    print(f"width {width}, hint {hint}: {path}, {work} proposals")
