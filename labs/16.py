# SPDX-License-Identifier: MIT
"""Lab 16. Learn a reverse-position alignment without recurrent states.

Try changing the order in the second fit. Which input will the second row read? Compare the two maps.
"""

import numpy as np

n = 4
# Rows of eye encode source symbols; target row i is source row n-1-i.
target = np.eye(n)[::-1]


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
    with np.testing.assert_raises(ValueError):
        read(np.array([[0.0, 1.0], [-np.inf, -np.inf]]))
    scores = fit(target)
    alignment = read(scores)
    print(np.round(alignment, 4))
    values = np.array([5.0, -2.0, 9.0, 3.0])
    print("soft read", (alignment @ values).round(4))
    assert np.array_equal(alignment.argmax(axis=1), np.arange(n)[::-1])
    assert np.allclose(np.diag(alignment[:, ::-1]), 0.9924, atol=0.0001)
    assert np.allclose(alignment @ values, [3.01, 8.95, -1.94, 4.99], atol=0.005)
    # A source padding mask must act before normalization.
    scores[:, -1] = -np.inf
    assert np.all(read(scores)[:, -1] == 0.0)
    print("masked first row", read(scores)[0].round(4))
    assert np.allclose(read(scores)[0], [1 / 3, 1 / 3, 1 / 3, 0.0])
    swap = read(fit(np.eye(n)[[0, 2, 1, 3]]))
    swapped = swap @ np.arange(1.0, 5.0)
    print("swap the middle positions", swapped.round(2))
    assert np.allclose(swapped, [1.02, 2.99, 2.01, 3.98], atol=0.005)
