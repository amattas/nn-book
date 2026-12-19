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
