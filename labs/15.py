"""Learn a reverse-position alignment without recurrent states."""
import numpy as np

n = 4
# Rows of eye encode source symbols; target row i is source row n-1-i.
target = np.eye(n)[::-1]


def read(scores):
    ex = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    scores = np.zeros((n, n))
    for _ in range(100):
        scores -= read(scores) - target  # gradient of summed cross-entropy
    alignment = read(scores)
    print(np.round(alignment, 4))
    values = np.array([5., -2., 9., 3.])
    print("soft read", alignment @ values)
    assert np.array_equal(alignment.argmax(axis=1), np.arange(n)[::-1])
    assert np.max(abs(alignment @ values - values[::-1])) < .2
    # A source padding mask must act before normalization.
    scores[:, -1] = -np.inf
    assert np.all(read(scores)[:, -1] == 0.)
    print("masked first row", read(scores)[0])
