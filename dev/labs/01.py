"""Information loss before training. Run with Python 3."""
from itertools import permutations
from collections import Counter, defaultdict
examples = list(permutations(range(3), 2))
def ceiling(encode):
    groups = defaultdict(Counter)
    for click, flash in examples:
        groups[encode(click, flash)][click < flash] += 1
    return sum(max(v.values()) for v in groups.values()) / len(examples)
counts = ceiling(lambda c, f: (1, 1))
times = ceiling(lambda c, f: (c, f))
print("counts", counts, "timestamps", times)
assert (counts, times) == (0.5, 1)
assert all((f-c > 0) == (c < f) for c, f in examples)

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
