# SPDX-License-Identifier: MIT
"""Lab 16. Learn a reverse-position alignment without recurrent states.

Try: Change the order in the second fit. Which input will the second row read? Compare the two maps.
"""

import numpy as np

n = 4
# Rows of eye encode source symbols; target row i is source row n-1-i.
target = np.eye(n)[::-1]
SWAP = [0, 2, 1, 3]

def read(scores):
    if not np.isfinite(scores).any(axis=1).all():
        raise ValueError("Each target needs at least one visible source position")
    ex = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def fit(target, lr=1.0):
    scores = np.zeros_like(target)
    for _ in range(100):
        scores -= lr * (read(scores) - target)
    return scores


if __name__ == "__main__":
    # Section 16.3 uses squared error on a weighted average.
    e = np.array([[0.0, np.log(3)]])
    notes = np.array([1.0, 5.0])
    c = (read(e) @ notes).item()
    gradient = read(e)[0] * (c - 5) * (notes - c)
    assert np.allclose(gradient, [0.75, -0.75]), gradient

    def loss(scores):
        return 0.5 * ((read(scores) @ notes).item() - 5) ** 2

    for j, d in enumerate(1e-5 * np.eye(2)):
        numeric = (loss(e + d) - loss(e - d)) / 2e-5
        assert np.isclose(gradient[j], numeric), (gradient[j], numeric)

    with np.testing.assert_raises(ValueError):
        read(np.array([[0.0, 1.0], [-np.inf, -np.inf]]))
    scores = fit(target)
    alignment = read(scores)
    print('alignment (rows are outputs, columns are input positions)', np.round(alignment, 4))
    values = np.array([5.0, -2.0, 9.0, 3.0])
    print("soft read", (alignment @ values).round(4))
    peaks = alignment.argmax(axis=1)
    assert np.array_equal(peaks, np.arange(n)[::-1]), f"{peaks=}"
    reverse_weights = np.diag(alignment[:, ::-1])
    assert np.allclose(reverse_weights, 0.9924, atol=0.0001), f"{reverse_weights=}"
    assert np.allclose(alignment @ values, [3.01, 8.95, -1.94, 4.99], atol=0.005), alignment @ values
    assert np.allclose(read(scores + 2), alignment), read(scores + 2)
    scores[:, -1] = -np.inf
    assert np.all(read(scores)[:, -1] == 0.0), read(scores)[:, -1]
    print("masked first row", read(scores)[0].round(4))
    assert np.allclose(read(scores)[0], [1 / 3, 1 / 3, 1 / 3, 0.0]), read(scores)[0]
    swap = read(fit(np.eye(n)[SWAP]))
    swapped = swap @ np.arange(1.0, 5.0)
    print("second read", swapped.round(2))
    if SWAP == [0, 2, 1, 3]:
        assert np.allclose(swapped, [1.02, 2.99, 2.01, 3.98], atol=0.005), swapped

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
