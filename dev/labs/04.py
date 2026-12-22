# SPDX-License-Identifier: MIT
"""Lab 04. A tiny lexical index, its cosine gradient, and a rank-one projection.

Try: At the end of the script, add a second report that uses both words:
    B4 = np.column_stack((B, [1, 1]))
    print(np.linalg.svd(B4, compute_uv=False))
Compare with the singular values of B printed above. Does the gap between
them grow?
"""

import numpy as np
from collections import Counter

docs = ["event disk disk", "event disk cache", "event cache", "event tape"]
vocab = sorted(set(" ".join(docs).split()))


def counts(text):
    c = Counter(text.split())
    return np.array([c[w] for w in vocab], dtype=float)


C = np.stack([counts(d) for d in docs], axis=1)
idf = np.log(len(docs) / np.count_nonzero(C, axis=1))
A = idf[:, None] * C


def normalize(X):
    n = np.linalg.norm(X, axis=0)
    if np.any(n == 0):
        raise ValueError("No searchable terms")
    return X / n


def index_documents(weighted):
    # A report with no searchable terms contributes zero to every ranking.
    lengths = np.linalg.norm(weighted, axis=0)
    return np.divide(weighted, lengths, out=np.zeros_like(weighted), where=lengths > 0)


index = index_documents(A)


def retrieve(query):
    return index.T @ normalize(idf * counts(query))


if __name__ == "__main__":
    print("Vocabulary", vocab, "IDF", idf.round(4))
    assert np.allclose(idf, np.log([2, 2, 1, 4])), f"{idf=}"
    assert np.allclose(C[:, 0], [0, 2, 1, 0]), f"{C[:, 0]=}"
    assert np.allclose(C.T @ counts("disk"), [2, 1, 0, 0]), f"{C.T @ counts('disk')=}"
    assert np.allclose(C.T @ counts("disk disk"), 2 * (C.T @ counts("disk"))), f"{C.T @ counts('disk disk')=}"
    weighted = np.array([[0, 2, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 2]]).T
    assert np.allclose(A / np.log(2), weighted), f"{A / np.log(2)=}"
    with_empty = index_documents(np.column_stack((A, idf * counts("event"))))
    assert np.allclose(with_empty[:, -1], 0), f"{with_empty[:, -1]=}"
    assert np.allclose(with_empty[:, :-1], index), f"{with_empty[:, :-1]=}"
    scores = retrieve("disk")
    print("disk", scores.round(5))
    assert np.allclose(scores, [1, 2**-0.5, 0, 0]), f"{scores=}"
    assert np.allclose(retrieve("disk disk"), scores), f"{retrieve('disk disk')=}, {scores=}"
    pair = retrieve("disk cache")
    print("disk cache", pair.round(5))
    assert np.allclose(pair, retrieve("cache disk")), f"{pair=}"
    assert np.allclose(pair, [2**-0.5, 1, 2**-0.5, 0]), f"{pair=}"
    for bad in ("event", "ssd"):
        try:
            retrieve(bad)
        except ValueError as err:
            print(bad, err)
        else:
            raise AssertionError("zero query accepted")
    q = np.array([1.0, 0.0])
    qh = q / np.linalg.norm(q)
    x = np.array([1.0, 1.0])

    def score(y):
        return qh @ normalize(y)

    grad = (qh - score(x) * normalize(x)) / np.linalg.norm(x)
    eps = 1e-5
    numeric = [(score(x + d * eps) - score(x - d * eps)) / (2 * eps) for d in np.eye(2)]
    print("gradient", grad.round(5))
    assert np.isclose(x @ grad, 0), f"{x @ grad=}"
    assert np.allclose(numeric, grad), f"{numeric=}"
    B = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    approx = (U[:, :1] * s[:1]) @ Vt[:1, :]
    assert np.allclose(s, [np.sqrt(3), 1]), f"{s=}"
    reduced = U[:, :1].T @ B
    assert np.allclose(reduced[:, 0], reduced[:, 2]), f"{reduced[:, 0]=}"
    print("singular values", s.round(5), "reconstruction", approx.round(5), sep="\n")
    assert np.allclose(approx, [[0.5, 1, 0.5], [0.5, 1, 0.5]]), f"{approx=}"
    assert np.isclose(np.linalg.norm(B - approx) ** 2, sum(s[1:] ** 2)), f"{np.linalg.norm(B - approx) ** 2=}"

    # Rank by dot product in the one-axis space. Cosines all tie there.
    query = U[:, 0] @ np.array([1.0, 0.0])
    dots = query * reduced[0]
    cosines = dots / (abs(query) * np.abs(reduced[0]))
    print("projected dot products", dots.round(5), "projected cosines", cosines)
    assert np.allclose(dots, [0.5, 1, 0.5]), f"{dots=}"
    assert np.allclose(cosines, 1), f"{cosines=}"
    raw_cosine = np.array([1.0, 0.0]) @ normalize(B[:, 2:3])
    assert np.allclose(raw_cosine, 0), f"{raw_cosine=}"

    disconnected = B * [1, 0, 1]
    axes, tied, rows = np.linalg.svd(disconnected, full_matrices=False)
    print("Without shared report, singular values", tied.round(5))
    assert np.allclose(tied, [1.0, 1.0]), f"{tied=}"
    best = (axes[:, :1] * tied[:1]) @ rows[:1, :]
    tied_error = np.linalg.norm(disconnected - best) ** 2
    assert np.isclose(tied_error, 1.0), f"{tied_error=}"
    rng = np.random.default_rng(4)
    random_axis = rng.normal(size=2)
    candidates = [np.array([1.0, 0.0]), np.array([1.0, 1.0]) / np.sqrt(2), random_axis / np.linalg.norm(random_axis)]
    errors = [np.linalg.norm(disconnected - np.outer(u, u) @ disconnected) ** 2 for u in candidates]
    print("Squared errors for disk, averaging and random axes", np.round(errors, 5))
    assert np.allclose(errors, 1.0), f"{errors=}"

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
