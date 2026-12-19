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


def tubelets(clip, frames):
    """Rows follow time, patch row, patch column. Keep RGB values in order."""
    t, h, w, c = clip.shape
    assert t % frames == h % 16 == w % 16 == 0
    blocks = clip.reshape(t // frames, frames, h // 16, 16, w // 16, 16, c)
    return blocks.transpose(0, 2, 4, 1, 3, 5, 6).reshape(-1, frames * 16 * 16 * c)


clip = np.zeros((8, 64, 64, 3), dtype=np.uint8)
clip[0, :16, :16] = 255
later = clip.copy()
later[[0, 1]] = clip[[1, 0]]
patches = tubelets(clip, 1)
pairs = tubelets(clip, 2)
assert patches.shape == (128, 768) and pairs.shape == (64, 1536)
assert not np.array_equal(pairs, tubelets(later, 2))
assert np.array_equal(pairs.reshape(64, 2, 768).mean(1),
                      tubelets(later, 2).reshape(64, 2, 768).mean(1))
samples = np.zeros(16000)
windows = np.lib.stride_tricks.sliding_window_view(samples, 320)
audio = len(windows[::320])
assert audio == 50 and len(windows[::160]) == 99
ids = [42, 6]
totals = np.array([len(ids) + audio + len(v) for v in (patches, pairs)])
assert totals.tolist() == [180, 116] and (totals**2).tolist() == [32400, 13456]
print("Positions and pair scores:", totals, totals**2)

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
