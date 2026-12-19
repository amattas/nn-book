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

# MIT License
#
# Copyright (c) 2026 Anthony Mattas and contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
