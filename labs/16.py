"""Learn byte merges, then differentiate a two-path unigram lattice."""
from collections import Counter
import numpy as np


def split(text):
    return [bytes([b]) for b in text.encode("utf-8")]


def merge(seq, pair):
    out = []
    i = 0
    while i < len(seq):
        if tuple(seq[i:i+2]) == pair:
            out.append(b"".join(pair))
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


words = list(map(split, ["low", "low", "lower", "lowest"]))
rules = []
for _ in range(2):
    counts = Counter(pair for w in words for pair in zip(w, w[1:]))
    best = min(counts, key=lambda p: (-counts[p], p))
    rules.append(best)
    words = [merge(w, best) for w in words]
    print(best, counts[best])
assert words[0] == [b"low"]
text = "lowly café"
tokens = split(text)
for rule in rules:
    tokens = merge(tokens, rule)
print(tokens)
assert b"".join(tokens).decode("utf-8") == text and len(tokens) == 9

# Vocabulary a, b, ab. Exclude an end symbol, as in the chapter.
def loss(z):
    p = np.exp(z - z.max())
    p /= p.sum()
    return -np.log(p[2] + p[0] * p[1])


z = np.log([.4, .4, .2])
h = np.array([0., 0., 1e-5])
g = (loss(z+h) - loss(z-h)) / (2*h[-1])
print("unigram loss and derivative", loss(z), g)
assert np.isclose(g, -4/15)
