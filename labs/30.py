# SPDX-License-Identifier: MIT
"""Lab 30. Count proposed moves, including those the search discards."""
import numpy as np


def solve(width, backward=False, dedup=False, target=14):
    checks = 0
    paths = np.array([[2]])
    work = 0
    kept = []
    for turn in range(1, 4):
        x = paths[:, -1]
        moves = np.column_stack((x + 3, 2 * x)).ravel()
        work += moves.size
        candidates = np.column_stack((np.repeat(paths, 2, axis=0), moves))
        score = np.abs(target - moves)
        if backward and turn == 2:
            # Invert both move types once, separately from forward proposals.
            parents = [target - 3]
            if target % 2 == 0:
                parents.append(target // 2)
            checks += 2
            score = np.where(np.isin(moves, parents), 0, score + 1)
        order = np.argsort(score, kind="stable")
        if dedup:
            _, first = np.unique(moves[order], return_index=True)
            order = order[np.sort(first)]
        paths = candidates[order[:width]]
        if width == 4 and turn == 2:
            print("all paths after move two", paths.tolist())
        kept.append(paths[:, -1].tolist())
    return paths[0].tolist(), work, kept, checks


for width, backward, merge, expected, cost, middle in [
    (1, False, False, [2, 5, 10, 13], 6, [10]),
    (2, False, False, [2, 5, 10, 13], 10, [10, 8]),
    (3, False, False, [2, 5, 10, 13], 12, [10, 8, 8]),
    (3, False, True, [2, 4, 7, 14], 12, [10, 8, 7]),
    (4, False, False, [2, 4, 7, 14], 14, [10, 8, 8, 7]),
    (2, True, False, [2, 4, 7, 14], 10, [7, 10]),
]:
    path, work, kept, checks = solve(width, backward, merge)
    assert checks == (2 if backward else 0)
    assert path == expected and work == cost and kept[1] == middle
    print(f"width {width}, backward {backward}, merge {merge}: middle {kept[1]}, path {path}, {work} proposals, {checks} predecessor checks")
