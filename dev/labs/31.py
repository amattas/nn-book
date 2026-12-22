# SPDX-License-Identifier: MIT
"""Lab 31. Count proposed moves, including those the search discards.

Try: Change WIDTH to 3. Which path disappears after move two?
"""
from itertools import product
from math import comb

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
        assert after_two == [
            [2, 5, 10],
            [2, 5, 8],
            [2, 4, 8],
            [2, 4, 7],
        ], f"{after_two=}"
    assert checks == (2 if backward else 0), f"{checks=}, {backward=}"
    assert path == expected, f"{path=}"
    assert work == cost, f"{work=}, {cost=}"
    assert kept[1] == middle, f"{middle=}, {kept=}"
    print(
        f"width {width}, backward {backward}, merge {merge}: list after move two {kept[1]}, path {path}, {work} proposals, {checks} predecessor checks"
    )


# Every three-move path from 2. Fifteen is out of reach, as the backward step predicts.
finals = []
for ops in product((0, 1), repeat=3):
    x = 2
    for op in ops:
        x = x + 3 if op == 0 else 2 * x
    finals.append(x)
assert sorted(finals) == [10, 11, 11, 13, 14, 16, 16, 20], f"{finals=}"
assert finals.count(14) == 1 and 15 not in finals


# Target 16 with at most two doublings. A merge key must hold everything that fixes the future.
def after_two_moves(limit=2):
    """Paths after two moves as (path, doublings left), in generation order (+3 first)."""
    rows = [([2], limit)]
    for _ in range(2):
        nxt = []
        for p, d in rows:  # each path proposes +3 first, then doubling if allowed
            nxt.append((p + [p[-1] + 3], d))
            if d > 0:
                nxt.append((p + [2 * p[-1]], d - 1))
        rows = nxt
    return rows


def can_win(path, left, target=16):
    return path[-1] + 3 == target or (left > 0 and 2 * path[-1] == target)


eights = [(p, d) for p, d in after_two_moves() if p[-1] == 8]
assert eights == [([2, 5, 8], 2), ([2, 4, 8], 0)], f"{eights=}"
assert [can_win(p, d) for p, d in eights] == [True, False]
print("target 16, two doublings: 2-5-8 can still win, 2-4-8 cannot")


# Section on search: one PUCT step from the figure (c = 1, equal priors 0.5, 9 root visits).
def puct(q, prior, n_parent, n_child, c=1.0):
    return q + c * prior * np.sqrt(n_parent) / (1 + n_child)


scores = puct(np.array([0.6, 0.2]), 0.5, 9, np.array([8, 1]))
assert np.allclose(scores, [0.6 + 1.5 / 9, 0.95]) and np.argmax(scores) == 1
assert round(scores[0], 3) == 0.767
q_after = (0.2 + -1) / 2
assert np.isclose(q_after, -0.4)
scores10 = puct(np.array([0.6, q_after]), 0.5, 10, np.array([8, 2]))
assert np.allclose(np.round(scores10, 3), [0.776, 0.127]) and np.argmax(scores10) == 0
assert np.isclose(
    puct(0.0, 0.001, 9, 0), 0.003
)  # a near-zero prior gets almost no bonus
print("PUCT scores", np.round(scores, 3), "then", np.round(scores10, 3))


# Training targets from visit counts and the cross-entropy term of the loss.
def targets(visits, tau):
    w = np.asarray(visits, float) ** (1 / tau)
    return w / w.sum()


pi = targets([8, 1], 1.0)
assert np.allclose(pi, [8 / 9, 1 / 9])
assert np.allclose(np.round(targets([8, 1], 0.5), 3), [0.985, 0.015])
ce = lambda p: -(pi * np.log(p)).sum()
assert np.isclose(ce(np.array([0.5, 0.5])), np.log(2)) and round(ce(pi), 3) == 0.349
print(
    f"cross-entropy {ce(np.array([0.5, 0.5])):.3f} at even odds, {ce(pi):.3f} at the search shares"
)


# Voting and checking. q is the chance that one sample is right.
def majority(q, n):
    return sum(
        comb(n, j) * q**j * (1 - q) ** (n - j) for j in range((n + 1) // 2, n + 1)
    )


def checked(q, n):
    return 1 - (1 - q) ** n


table = {
    q: [round(f(q, n), 3) for f in (majority, checked) for n in (3, 5)]
    for q in (0.4, 0.5, 0.6)
}
assert table == {
    0.4: [0.352, 0.317, 0.784, 0.922],
    0.5: [0.5, 0.5, 0.875, 0.969],
    0.6: [0.648, 0.683, 0.936, 0.99],
}, f"{table=}"
assert np.isclose(majority(0.6, 3) - 0.6, 0.6 * 0.4 * 0.2)

# Three answers with chances 0.4, 0.3, 0.3; three draws; ties broken uniformly.
win = 0.0
for draws in product(range(3), repeat=3):
    chance = np.prod([(0.4, 0.3, 0.3)[d] for d in draws])
    counts = np.bincount(draws, minlength=3)
    top = np.flatnonzero(counts == counts.max())
    win += chance * (0 in top) / len(top)
assert np.isclose(win, 0.424), f"{win=}"
for q, (m3, m5, c3, c5) in table.items():
    print(f"q {q}: majority of 3 {m3}, of 5 {m5}; best of 3 checked {c3}, of 5 {c5}")
print(f"three answers, majority of 3: {win:.3f}")

# MIT License
#
# Copyright (c) 2026 Anthony Mattas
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
