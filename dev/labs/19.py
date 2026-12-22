# SPDX-License-Identifier: MIT
"""Lab 19. Learn byte merges, compare three segmentation rules, then
differentiate a two-path unigram lattice and count multimodal positions.

Try: At the end of the script, add lowly to the low words and learn three merges:
    print(learn(["low", "low", "lower", "lowest", "lowly"], 3)[0])
Which merge comes third, and why?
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


def learn(names, steps, reverse=False):
    """Merge the most frequent adjacent pair. Break ties alphabetically,
    or in reverse alphabetical order."""
    words = [split(w) for w in names]
    rules = []
    for _ in range(steps):
        counts = Counter(pair for w in words for pair in zip(w, w[1:]))
        top = max(counts.values())
        tied = sorted(p for p in counts if counts[p] == top)
        best = tied[-1] if reverse else tied[0]
        rules.append(best)
        words = [merge(w, best) for w in words]
    return rules, words


def encode(text, rules):
    tokens = split(text)
    for rule in rules:
        tokens = merge(tokens, rule)
    return tokens


def token_ids(tokens, rules):
    """Bytes keep their values 0-255. Merge k (from zero) gets ID 256 + k."""
    made = {b"".join(r): 256 + k for k, r in enumerate(rules)}
    return [t[0] if len(t) == 1 else made[t] for t in tokens]


def forward(text, vocab):
    """F[j] sums the weights of all segmentations of text[:j]."""
    F = np.zeros(len(text) + 1)
    F[0] = 1.0
    for j in range(1, len(text) + 1):
        for i in range(j):
            F[j] += F[i] * vocab.get(text[i:j], 0.0)
    return F


def backward(text, vocab):
    """G[i] sums the weights of all segmentations of text[i:]."""
    n = len(text)
    G = np.zeros(n + 1)
    G[n] = 1.0
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n + 1):
            G[i] += vocab.get(text[i:j], 0.0) * G[j]
    return G


def expected_counts(text, vocab):
    F, G = forward(text, vocab), backward(text, vocab)
    counts = dict.fromkeys(vocab, 0.0)
    for i in range(len(text)):
        for j in range(i + 1, len(text) + 1):
            if text[i:j] in vocab:
                counts[text[i:j]] += F[i] * vocab[text[i:j]] * G[j] / F[-1]
    return counts, sum(counts.values())


def best_path(text, vocab):
    """Replace the sum in forward() by a maximum and remember the winner."""
    best = [1.0] + [0.0] * len(text)
    back = [0] * (len(text) + 1)
    for j in range(1, len(text) + 1):
        for i in range(j):
            w = best[i] * vocab.get(text[i:j], 0.0)
            if w > best[j]:
                best[j], back[j] = w, i
    pieces, j = [], len(text)
    while j > 0:
        pieces.insert(0, text[back[j] : j])
        j = back[j]
    return pieces, best[-1]


def longest_match(text, vocab):
    pieces, i = [], 0
    while i < len(text):
        for j in range(len(text), i, -1):
            if text[i:j] in vocab:
                pieces.append(text[i:j])
                i = j
                break
        else:
            return ["[UNK]"]  # one unknown symbol for the whole word
    return pieces


def tubelets(clip, frames):
    """Rows follow time, patch row, patch column. Keep RGB values in order."""
    t, h, w, c = clip.shape
    assert t % frames == h % 16 == w % 16 == 0, (clip.shape, frames)
    blocks = clip.reshape(t // frames, frames, h // 16, 16, w // 16, 16, c)
    # Move patch row and column beside time group. Flatten the remaining
    # axes in frame, pixel row, pixel column, channel order.
    return blocks.transpose(0, 2, 4, 1, 3, 5, 6).reshape(-1, frames * 16 * 16 * c)


UNIGRAM = ("a", "b", "ab")


def loss(z):
    p = np.exp(z - z.max())
    return -np.log(forward("ab", dict(zip(UNIGRAM, p / p.sum())))[-1])


if __name__ == "__main__":
    # 1. The log reader knows lab7 and lab8. Both tie breaks end at lab.
    for reverse, first in ((False, (b"a", b"b")), (True, (b"l", b"a"))):
        lab_rules, _ = learn(["lab7", "lab8"], 2, reverse)
        print("lab merges", lab_rules)
        assert lab_rules[0] == first, lab_rules
        assert lab_rules[-1][0] + lab_rules[-1][1] == b"lab", lab_rules
    lab_rules, _ = learn(["lab7", "lab8"], 2)
    lab9 = encode("lab9", lab_rules)
    ids = token_ids(lab9, lab_rules)
    print("lab9", lab9, ids)
    assert lab9 == [b"lab", b"9"] and ids == [257, 57], (lab9, ids)
    assert len(encode("lab10", lab_rules)) == 3
    assert token_ids(encode("lab8", lab_rules), lab_rules) == [257, 56]

    # 2. On low, low, lower, lowest the tie break changes the first piece.
    rules, words = learn(["low", "low", "lower", "lowest"], 2)
    flipped, flipped_words = learn(["low", "low", "lower", "lowest"], 2, reverse=True)
    print("low merges", rules, "reversed", flipped)
    assert rules == [(b"l", b"o"), (b"lo", b"w")], rules
    assert flipped == [(b"o", b"w"), (b"l", b"ow")], flipped
    assert words[0] == flipped_words[0] == [b"low"], (words, flipped_words)
    assert encode("lo", rules) == [b"lo"] and encode("lo", flipped) == [b"l", b"o"]
    text = "lowly café"
    tokens = encode(text, rules)
    print(text, tokens)
    assert b"".join(tokens).decode("utf-8") == text, tokens
    assert len(text.encode("utf-8")) == 11 and len(tokens) == 9, tokens
    assert tokens[-2:] == [b"\xc3", b"\xa9"], tokens[-2:]
    assert len(encode("lowly cafe", rules)) == 8
    accent = encode(text, rules + [(b"\xc3", b"\xa9")])
    assert len(accent) == 8 and accent[-1] == "é".encode(), accent

    # 3. Three rules, one word, one vocabulary (invented probabilities).
    abc = {"a": 0.2, "b": 0.2, "c": 0.2, "ab": 0.1, "bc": 0.3}
    bpe = [b.decode() for b in encode("abc", [(b"a", b"b"), (b"b", b"c")])]
    bpe_flipped = [b.decode() for b in encode("abc", [(b"b", b"c"), (b"a", b"b")])]
    greedy = longest_match("abc", abc)
    unigram, weight = best_path("abc", abc)
    print("abc: BPE", bpe, "flipped", bpe_flipped, "greedy", greedy, "unigram", unigram)
    assert bpe == greedy == ["ab", "c"] and bpe_flipped == unigram == ["a", "bc"]
    assert np.isclose(weight, 0.06) and np.isclose(forward("abc", abc)[-1], 0.088)
    no_c = {k: v for k, v in abc.items() if k != "c"}
    assert longest_match("abc", no_c) == ["[UNK]"] and best_path("abc", no_c)[0] == [
        "a",
        "bc",
    ]

    # 4. Differentiate the two-path lattice for ab (invented probabilities).
    p = np.array([0.4, 0.4, 0.2])
    vocab = dict(zip(UNIGRAM, p))
    assert np.allclose(forward("ab", vocab), [1.0, 0.4, 0.36])
    assert np.allclose(backward("ab", vocab), [0.36, 0.4, 1.0])
    counts, pieces = expected_counts("ab", vocab)
    c = np.array([counts[u] for u in UNIGRAM])
    assert np.allclose(c, [4 / 9, 4 / 9, 5 / 9]) and np.isclose(pieces, 13 / 9), (
        c,
        pieces,
    )
    g = p * pieces - c
    z = np.log(p)
    numeric = [(loss(z + h) - loss(z - h)) / 2e-5 for h in 1e-5 * np.eye(3)]
    assert np.allclose(g, numeric, rtol=0, atol=1e-8), (g, numeric)
    assert (
        np.isclose(g[-1], -4 / 15)
        and np.isclose(g[0], 2 / 15)
        and np.isclose(g.sum(), 0)
    )
    em = c / pieces
    assert np.allclose(em, [4 / 13, 4 / 13, 5 / 13]), em
    sample_ab = vocab["ab"] * forward("ab", vocab)[0] / forward("ab", vocab)[-1]
    assert np.isclose(sample_ab, 5 / 9), sample_ab
    print(f"unigram loss {loss(z):.6f}, gradient", g.round(6), "EM update", em.round(4))

    # 5. Patches, tubelets and the order of two frames.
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
    assert np.array_equal(
        means, swapped_means
    ), f"{np.count_nonzero(means != swapped_means)=}"
    # Separate weights per frame see the swap.
    W = np.random.default_rng(18).normal(size=(1536, 128))
    assert not np.allclose(
        pairs @ W, swapped @ W
    ), f"{np.max(np.abs(pairs @ W - swapped @ W))=}"
    # A shared feature map across time ignores the frame order.
    tied = np.tile(W[:768], (2, 1))
    assert np.allclose(pairs @ tied, swapped @ tied), pairs @ tied

    # 6. Count positions for one second.
    samples = np.zeros(16000)
    windows = np.lib.stride_tricks.sliding_window_view(samples, 320)
    audio = len(windows[::320])
    assert audio == 50, audio
    assert len(windows[::160]) == 99, len(windows[::160])
    totals = np.array([len(ids) + audio + len(v) for v in (patches, pairs)])
    assert totals.tolist() == [180, 116], totals
    assert (totals**2).tolist() == [32400, 13456], totals**2
    savings = 100 * (1 - totals[1] ** 2 / totals[0] ** 2)
    assert round(savings) == 58, f"Score count fell by {savings:.2f}%"
    d = W.shape[1]
    projection_sizes = [x.shape[1] * d + d for x in (patches, pairs)]
    assert projection_sizes == [98432, 196736], f"{projection_sizes=}"
    print("Positions and pair scores:", totals, totals**2)
    longer = totals - len(ids) + len(tokens)
    print("With lowly café:", longer, longer**2)
    assert longer.tolist() == [187, 123], longer
    assert (longer**2).tolist() == [34969, 15129], longer**2
    merged = totals - len(ids) + len(accent)
    assert merged.tolist() == [186, 122] and (longer**2 - merged**2).tolist() == [
        373,
        245,
    ]
    print("With an é entry:", merged, merged**2)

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
