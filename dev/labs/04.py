# SPDX-License-Identifier: MIT
"""Lab 04. A tiny lexical index, its cosine gradient, and a rank-one projection.

Try: Remove the middle column of B. Are the two singular values still distinct?
"""

import numpy as np
from collections import Counter

docs = ["log disk disk", "log disk cache", "log cache", "log tape"]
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
    assert np.allclose(idf, np.log([2, 2, 1, 4]))
    with_empty = index_documents(np.column_stack((A, idf * counts("log"))))
    assert np.allclose(with_empty[:, -1], 0)
    assert np.allclose(with_empty[:, :-1], index)
    scores = retrieve("disk")
    print("disk", scores.round(5))
    assert np.allclose(scores, [1, 2**-0.5, 0, 0])
    assert np.allclose(retrieve("disk disk"), scores)
    for bad in ("log", "ssd"):
        try:
            retrieve(bad)
        except ValueError as err:
            print(bad, err)
        else:
            raise AssertionError("zero query accepted")
    q = np.array([1.0, 0.0])
    x = np.array([1.0, 1.0])

    def score(y):
        return q @ normalize(y)

    grad = (q - score(x) * normalize(x)) / np.linalg.norm(x)
    eps = 1e-5
    numeric = [(score(x + d * eps) - score(x - d * eps)) / (2 * eps) for d in np.eye(2)]
    print("gradient", grad.round(5))
    assert np.isclose(x @ grad, 0)
    assert np.allclose(numeric, grad)
    B = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    disconnected = B * [1, 0, 1]
    axes, tied, rows = np.linalg.svd(disconnected, full_matrices=False)
    print("Without shared report, singular values", tied.round(5))
    assert np.allclose(tied, [1.0, 1.0])
    best = (axes[:, :1] * tied[:1]) @ rows[:1, :]
    assert np.isclose(np.linalg.norm(disconnected - best) ** 2, 1.0)
    U, s, Vt = np.linalg.svd(B, full_matrices=False)
    approx = (U[:, :1] * s[:1]) @ Vt[:1, :]
    assert np.allclose(s, [np.sqrt(3), 1])
    reduced = U[:, :1].T @ B
    assert np.allclose(reduced[:, 0], reduced[:, 2])
    print("singular values", s.round(5), "reconstruction", approx.round(5), sep="\n")
    assert np.allclose(approx, [[0.5, 1, 0.5], [0.5, 1, 0.5]])
    assert np.isclose(np.linalg.norm(B - approx) ** 2, sum(s[1:] ** 2))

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
