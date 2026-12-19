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
