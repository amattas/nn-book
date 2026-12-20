# SPDX-License-Identifier: MIT
"""Lab 30. Count proposed moves, including those the search discards.

Try: Change WIDTH to 3. Which path disappears after move two?
"""
import numpy as np

WIDTH = 4

def solve(width, backward=False, dedup=False, target=14):
    checks = 0
    paths = np.array([[2]])
    work = 0
    kept = []
    parents = []
    for turn in range(1, 4):
        x = paths[:, -1]
        moves = np.column_stack((x + 3, 2 * x)).ravel()
        work += moves.size
        candidates = np.column_stack((np.repeat(paths, 2, axis=0), moves))
        distance = np.abs(target - moves)
        priority = distance
        if backward and turn == 2:
            # Invert both move types once, separately from forward proposals.
            parents = [target - 3]
            checks += 1  # subtract three
            checks += 1  # check parity and halve if possible
            if target % 2 == 0:
                parents.append(target // 2)
            priority = np.where(np.isin(moves, parents), 0, distance + 1)
        order = np.argsort(priority, kind="stable")
        if dedup:
            _, first = np.unique(moves[order], return_index=True)
            order = order[np.sort(first)]
        paths = candidates[order[:width]]
        if turn == 2:
            after_two = paths.tolist()
        kept.append(paths[:, -1].tolist())
    return paths[0].tolist(), work, kept, checks, parents, after_two


print(f"width {WIDTH}, paths after move two", solve(WIDTH)[-1])


for width, backward, merge, expected, cost, middle in [
    (1, False, False, [2, 5, 10, 13], 6, [10]),
    (2, False, False, [2, 5, 10, 13], 10, [10, 8]),
    (2, False, True, [2, 5, 10, 13], 10, [10, 8]),
    (3, False, False, [2, 5, 10, 13], 12, [10, 8, 8]),
    (3, False, True, [2, 4, 7, 14], 12, [10, 8, 7]),
    (4, False, False, [2, 4, 7, 14], 14, [10, 8, 8, 7]),
    (2, True, False, [2, 4, 7, 14], 10, [7, 10]),
]:
    path, work, kept, checks, parents, after_two = solve(width, backward, merge)
    if backward:
        assert sorted(parents) == [7, 11], f"{parents=}"
    elif width == 2:
        assert after_two == [[2, 5, 10], [2, 5, 8]], f"{after_two=}"
    elif width == 4:
        assert after_two == [[2, 5, 10], [2, 5, 8], [2, 4, 8], [2, 4, 7]], f"{after_two=}"
    assert checks == (2 if backward else 0), f"{checks=}, {backward=}"
    assert path == expected, f"{path=}"
    assert work == cost, f"{work=}, {cost=}"
    assert kept[1] == middle, f"{middle=}, {kept=}"
    print(f"width {width}, backward {backward}, merge {merge}: list after move two {kept[1]}, path {path}, {work} proposals, {checks} predecessor checks")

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
