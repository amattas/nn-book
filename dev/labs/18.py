# SPDX-License-Identifier: MIT
"""Lab 18. Learn byte merges, then differentiate a two-path unigram lattice.

Try: Change the pair tie break in min. Does lo still become one piece? Inspect rules.
"""

from collections import Counter
import numpy as np

def split(text):
    return [bytes([b]) for b in text.encode("utf-8")]

def merge(seq, pair):
    out = []
    i = 0
    while i < len(seq):
        if tuple(seq[i : i + 2]) == pair:
            out.append(b"".join(pair))
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out

def tubelets(clip, frames):
    """Rows follow time, patch row, patch column. Keep RGB values in order."""
    t, h, w, c = clip.shape
    assert t % frames == h % 16 == w % 16 == 0, (clip.shape, frames)
    blocks = clip.reshape(t // frames, frames, h // 16, 16, w // 16, 16, c)
    # Move patch row and column beside time group. Flatten the remaining
    # axes in frame, pixel row, pixel column, channel order.
    return blocks.transpose(0, 2, 4, 1, 3, 5, 6).reshape(-1, frames * 16 * 16 * c)

def path_mass(p):
    # Each position stores the total weight of all paths to that boundary.
    vocab = dict(zip(("a", "b", "ab"), p))
    text = "ab"
    mass = np.zeros(len(text) + 1)
    mass[0] = 1.0
    for end in range(1, len(text) + 1):
        for start in range(end):
            mass[end] += mass[start] * vocab.get(text[start:end], 0.0)
    return mass

def loss(z):
    p = np.exp(z - z.max())
    return -np.log(path_mass(p / p.sum())[-1])

if __name__ == "__main__":
    words = list(map(split, ["low", "low", "lower", "lowest"]))
    rules = []
    for _ in range(2):
        counts = Counter(pair for w in words for pair in zip(w, w[1:]))
        if not rules:
            assert counts[(b"l", b"o")] == counts[(b"o", b"w")] == 4, counts
        best = min(counts, key=lambda p: (-counts[p], p))
        rules.append(best)
        words = [merge(w, best) for w in words]
        print(
            f"merge {len(rules)}: {best[0].decode()} + {best[1].decode()} ({counts[best]} times)"
        )
    assert rules == [(b"l", b"o"), (b"lo", b"w")], rules
    short = split("lo")
    for rule in rules:
        short = merge(short, rule)
    print("lo", short)
    assert short == [b"lo"], short
    assert words[0] == [b"low"], words[0]
    text = "lowly café"
    tokens = split(text)
    for rule in rules:
        tokens = merge(tokens, rule)
    print("lowly café", tokens)
    assert b"".join(tokens).decode("utf-8") == text, tokens
    assert len(tokens) == 9, tokens
    plain = split("lowly cafe")
    for rule in rules:
        plain = merge(plain, rule)
    assert len(plain) == 8, plain

    p = np.array([0.4, 0.4, 0.2])
    assert np.allclose(path_mass(p), [1.0, 0.4, 0.36]), path_mass(p)
    z = np.log(p)
    g = p * (13 / 9) - np.array([4 / 9, 4 / 9, 5 / 9])
    numeric = [(loss(z + h) - loss(z - h)) / 2e-5 for h in 1e-5 * np.eye(3)]
    assert np.allclose(g, numeric, rtol=0, atol=1e-8), g
    assert np.isclose(g[-1], -4 / 15), g[-1]
    assert np.isclose(g[0], 2 / 15), g
    print(f"unigram loss {loss(z):.6f}, gradient", g.round(6))

    clip = np.zeros((8, 64, 64, 3), dtype=np.uint8)
    clip[0, :16, 32:48] = 255
    later = clip.copy()
    later[[0, 1]] = clip[[1, 0]]
    patches = tubelets(clip, 1)
    pairs = tubelets(clip, 2)
    assert patches.shape == (128, 768), patches.shape
    assert pairs.shape == (64, 1536), pairs.shape
    swapped = tubelets(later, 2)
    assert not np.array_equal(pairs, swapped), f"{np.count_nonzero(pairs != swapped)=}"
    means = pairs.reshape(64, 2, 768).mean(1)
    swapped_means = swapped.reshape(64, 2, 768).mean(1)
    assert np.array_equal(means, swapped_means), f"{np.count_nonzero(means != swapped_means)=}"
    # Separate weights per frame see the swap.
    W = np.random.default_rng(18).normal(size=(1536, 128))
    assert not np.allclose(pairs @ W, swapped @ W), f"{np.max(np.abs(pairs @ W - swapped @ W))=}"
    # A shared feature map across time ignores the frame order.
    tied = np.tile(W[:768], (2, 1))
    assert np.allclose(pairs @ tied, swapped @ tied), pairs @ tied
    samples = np.zeros(16000)
    windows = np.lib.stride_tricks.sliding_window_view(samples, 320)
    audio = len(windows[::320])
    assert audio == 50, audio
    assert len(windows[::160]) == 99, len(windows[::160])
    ids = [42, 6]  # lab9 uses lab (42) and 9 (6).
    totals = np.array([len(ids) + audio + len(v) for v in (patches, pairs)])
    assert totals.tolist() == [180, 116], totals
    assert (totals**2).tolist() == [32400, 13456], totals**2
    savings = 100 * (1 - totals[1]**2 / totals[0]**2)
    assert round(savings) == 58, f"Score count fell by {savings:.2f}%"
    d = W.shape[1]
    projection_sizes = [x.shape[1] * d + d for x in (patches, pairs)]
    assert projection_sizes == [98432, 196736], f"{projection_sizes=}"
    print("Positions and pair scores:", totals, totals**2)
    assert len(text.encode("utf-8")) == 11, text
    assert tokens[-2:] == [b"\xc3", b"\xa9"], tokens[-2:]
    longer = totals - len(ids) + len(tokens)
    print("With lowly café:", longer, longer**2)
    assert longer.tolist() == [187, 123], longer
    assert (longer**2).tolist() == [34969, 15129], longer**2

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
