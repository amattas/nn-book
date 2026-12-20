# SPDX-License-Identifier: MIT
"""Lab 01. Which questions survive when we throw away the times?

Try: Change the gap question in the loop to test a one-step gap.
"""

from itertools import permutations
from collections import Counter, defaultdict

# Each pair gives the click time and flash time, in that order.
examples = list(permutations(range(3), 2))
assert len(examples) == 6 and sum(c < f for c, f in examples) == 3


def ceiling(encode, question, recordings=examples):
    """Best possible number correct by choosing each group's majority answer."""
    groups = defaultdict(Counter)
    for click, flash in recordings:
        groups[encode(click, flash)][question(click, flash)] += 1
    return sum(max(v.values()) for v in groups.values())


def click_first(c, f):
    return c < f


def counts(c, f):
    return (1, 1)


if __name__ == "__main__":
    for name, encode, expected in [
        ("Counts", counts, (3, 4)),
        ("Order bit", click_first, (6, 4)),
        ("Times", lambda c, f: (c, f), (6, 6)),
    ]:
        order = ceiling(encode, click_first)
        gap = ceiling(encode, lambda c, f: abs(c - f) == 2)
        print(f"{name}: best score for click first {order}/6, two-step gap {gap}/6")
        assert (order, gap) == expected

    assert ceiling(lambda c, f: c, click_first) == 5
    assert ceiling(lambda c, f: f == 2, click_first) == 5
    assert ceiling(counts, click_first, examples[:-1]) == 3
    weights, bias = (-1, 1), 0
    for c, f in examples:
        score = weights[0] * c + weights[1] * f + bias
        assert (score >= 0) == click_first(c, f)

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
