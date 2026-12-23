# SPDX-License-Identifier: MIT
"""Lab 23. What one clue is worth, what pretraining hands to a new task, how a
fixed compute budget splits between weights and tokens, and how alike two
documents are."""
import numpy as np

STEPS = 200

# Part 1. Two fixed-context probes on a balanced disambiguation task.
# ('the', hidden word, right clue), class 0 = bat, 1 = bank
samples = [("the", "bat", "flew"), ("the", "bank", "lent")] * 16
y = np.array([int(word == "bank") for left, word, right in samples])
t = np.eye(2)[y]
left = np.ones((len(y), 1))
right = np.array([[1 if clue == "lent" else -1] for _, _, clue in samples])


def softmax(z):
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def evaluate(x, w, y=y):
    p = softmax(x @ w.T)
    return p, -np.log(p[np.arange(len(y)), y]).mean()


for name, x in [("prefix", left), ("both_sides", np.hstack([left, right]))]:
    w = np.array([[1.0], [0.0]]) if name == "prefix" else np.zeros((2, x.shape[1]))
    for step in range(STEPS + 1):
        p, loss = evaluate(x, w)
        if step == 0 and name == "prefix":
            print(f"initial prefix loss {loss:.5f} nats")
            assert np.array_equal(w[:, 0], [1.0, 0.0]), w
            assert round(loss, 3) == 0.813, f"{loss=}"
        if step < STEPS:
            w -= 0.5 * (p - t).T @ x / len(y)
    print(f"{name} {loss:.5f} nats, {np.exp(loss):.5f} effective alternatives")
    if name == "prefix":
        accuracy = np.mean(p.argmax(axis=1) == y)
        print(f"prefix accuracy {accuracy:.3f}")
        assert accuracy == 0.5, f"{accuracy=}"
        assert abs(loss - np.log(2)) < 1e-3, f"{loss=}"
    else:
        assert round(loss, 3) == 0.005, f"{loss=}"
        assert round(np.exp(loss), 3) == 1.005, f"{loss=}"
        swapped = x.copy()
        swapped[:, 1] *= -1
        wrong, wrong_loss = evaluate(swapped, w)
        print(f"swapped verbs: {wrong_loss:.3f} nats")
        assert np.all(wrong.argmax(axis=1) != y), f"{wrong=}"
        assert round(wrong_loss, 3) == 5.294, f"{wrong_loss=}"
        # Keep training on the original verbs, then test both sets again.
        for _ in range(STEPS):
            w -= 0.5 * (p - t).T @ x / len(y)
            p, longer_loss = evaluate(x, w)
        _, longer_wrong = evaluate(swapped, w)
        print(
            f"after {2*STEPS} steps: original {longer_loss:.5f}, swapped {longer_wrong:.3f} nats"
        )
        assert longer_loss < loss and longer_wrong > wrong_loss
        assert round(longer_loss, 5) == 0.00251, longer_loss
        assert round(longer_wrong, 3) == 5.988, longer_wrong

# Part 2. Pretrain word vectors by guessing a hidden verb, then reuse them.
words = [
    "bank",
    "loan",
    "interest",
    "deposit",
    "mortgage",
    "river",
    "flood",
    "fish",
    "cleanup",
]
verbs = ["lent", "charged", "flooded", "eroded"]
finance, environment = words[1:5], words[5:]
index = {w: i for i, w in enumerate(words)}
# Unlabeled sentences such as "the bank ___ the loan": each context word
# appears with every verb of its topic; "bank" appears with all four.
pairs = (
    [(c, v) for c in finance for v in verbs[:2]]
    + [(c, v) for c in environment for v in verbs[2:]]
    + [("bank", v) for v in verbs]
)
context = np.array([index[c] for c, _ in pairs])
hidden = np.array([verbs.index(v) for _, v in pairs])
rng = np.random.default_rng(0)
E = rng.normal(0, 0.5, (len(words), 2))  # one 2-number vector per word
W = np.zeros((len(verbs), 2))  # verb scores from a word vector
for step in range(301):
    p, pre_loss = evaluate(E[context], W, hidden)
    p[np.arange(len(hidden)), hidden] -= 1
    p /= len(hidden)  # p is now dL/dz for each sentence
    if step == 0:
        print(f"pretraining loss {pre_loss:.3f} nats at the start")
        assert np.isclose(pre_loss, np.log(4))
    if step < 300:
        grad_h = p @ W
        W -= p.T @ E[context]  # step size 1 on the mean gradient
        np.add.at(E, context, -grad_h)
print(f"pretraining loss {pre_loss:.3f} nats after 300 steps")
assert round(pre_loss, 3) == 0.833, pre_loss
# Floor: a topic word cannot separate its two verbs, and bank cannot separate four.
floor = (16 * np.log(2) + 4 * np.log(4)) / len(pairs)
print(f"best possible pretraining loss {floor:.4f} nats")
assert len(pairs) == 20 and round(floor, 3) == 0.832, floor
assert 0 < pre_loss - floor < 0.002, (pre_loss, floor)
first = {w: E[index[w], 0] for w in words}
print("first coordinate: " + ", ".join(f"{w} {v:.2f}" for w, v in first.items()))
assert all(first[w] > 1.5 for w in finance), first
assert all(first[w] < -1.5 for w in environment), first
assert abs(first["bank"]) < 0.1, first


def counts(story):
    x = np.zeros(len(words))
    for w in story:
        x[index[w]] += 1
    return x


def pretrained(story):
    return E[[index[w] for w in story]].mean(axis=0)


# The teacher labels two stories. The test stories use other topic words.
labeled = [(["bank", "loan"], 0), (["bank", "river"], 1)]
test = [(["bank", w], 0) for w in finance[1:]] + [
    (["bank", w], 1) for w in environment[1:]
]
results = {}
for name, features in [("scratch", counts), ("pretrained", pretrained)]:
    X = np.array([features(s) for s, _ in labeled])
    labels = np.array([c for _, c in labeled])
    head = np.zeros((2, X.shape[1] + 1))  # weights and bias
    X1 = np.hstack([X, np.ones((len(X), 1))])
    for _ in range(STEPS):
        p, _ = evaluate(X1, head, labels)
        head -= 0.5 * (p - np.eye(2)[labels]).T @ X1 / len(labels)
    Xt = np.array([features(s) for s, _ in test])
    Xt = np.hstack([Xt, np.ones((len(Xt), 1))])
    truth = np.array([c for _, c in test])
    p, test_loss = evaluate(Xt, head, truth)
    accuracy = np.mean(p.argmax(axis=1) == truth)
    if name == "scratch":
        # Every test story gets an even split; argmax files each tie as finance.
        assert np.allclose(p, 0.5) and np.all(p.argmax(axis=1) == 0), p
    results[name] = (head.size, accuracy, test_loss)
    print(
        f"{name} head: {head.size} parameters, test accuracy {accuracy:.3f}, "
        f"loss {test_loss:.4f} nats"
    )
assert results["scratch"][:2] == (20, 0.5), results
assert np.isclose(results["scratch"][2], np.log(2)), results
assert results["pretrained"][:2] == (6, 1.0), results
assert round(results["pretrained"][2], 4) == 0.0075, results

# Part 3. Illustrative equal-exponent compute allocation.
budget = 6e18
# Search a log grid before comparing with the analytic prediction.
sizes = np.logspace(7, 11, 81)
tokens = budget / (6 * sizes)
penalty = sizes ** (-0.5) + tokens ** (-0.5)
opt_n = sizes[penalty.argmin()]
assert np.isclose(opt_n, np.sqrt(budget / 6)), f"{opt_n=}"
opt_d = budget / (6 * opt_n)
print(f"illustrative optimal parameters {opt_n:,.0f}, tokens {opt_d:,.0f}")
assert np.isclose(opt_n, 1e9), f"{opt_n=}"
assert np.isclose(opt_d, 1e9), f"{opt_d=}"
best = opt_n**-0.5 + opt_d**-0.5
big = (4 * opt_n) ** -0.5 + (budget / (6 * 4 * opt_n)) ** -0.5
print(f"excess loss {best:.3g} at the best size, {big:.3g} at four times it")
assert round(best, 7) == 6.32e-5 and round(big, 7) == 7.91e-5, (best, big)
assert np.isclose(big / best, 1.25)

# Part 4. Overlap between documents, then what repeated copies do to counts.
mill = "a flood wore away the bank by the old mill".split()
dateline = ["on", "monday"] + mill
reworded = "the river flooded and the bank by the mill washed away".split()
one_word = ["washed" if w == "wore" else w for w in mill]


def overlap(a, b, n=3):
    """Runs of n words in both documents, and in either; Jaccard is the ratio."""
    runs = [{tuple(d[i : i + n]) for i in range(len(d) - n + 1)} for d in (a, b)]
    return len(runs[0] & runs[1]), len(runs[0] | runs[1])


page = [str(i) for i in range(500)]  # 500 different words
edited = page[:250] + ["changed"] + page[251:]
for name, a, b, n, expected in [
    ("dateline added", mill, dateline, 3, (8, 10)),
    ("reworded report", mill, reworded, 3, (2, 15)),
    ("one word changed", mill, one_word, 3, (5, 11)),
    ("one word in 500 changed", page, edited, 3, (495, 501)),
    ("dateline added", mill, dateline, 5, (6, 8)),
]:
    both, either = overlap(a, b, n)
    print(f"{name}, runs of {n}: {both}/{either} = {both/either:.2f}")
    assert (both, either) == expected, (name, both, either)

others = [f"it wore away the {w}".split() for w in ("paint", "steps", "road", "hull")]
prompt = ["wore", "away", "the"]
for copies, expected in [(1, 0.2), (16, 0.8)]:
    follows = [
        d[i + 3] for d in others + [mill] * copies for i in range(len(d) - 3)
        if d[i : i + 3] == prompt
    ]
    share = follows.count("bank") / len(follows)
    print(f"mill story copies {copies}: chance of bank {share:.2f}")
    assert np.isclose(share, expected), share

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
