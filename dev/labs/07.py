"""Learn 3 by 3 templates, holding out translated bars for the test."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def bars(centers):
    images, labels = [], []
    for i, j in centers:
        for cls in (0, 1):
            a = np.zeros((9, 9))
            if cls == 0:
                a[i-1:i+2, j] = 1
            else:
                a[i, j-1:j+2] = 1
            images.append(a)
            labels.append(cls)
    return sliding_window_view(np.array(images), (3, 3), axis=(1, 2)
                               ).reshape(len(images), 49, 9), np.array(labels)


def forward(P, y, K):
    # Each example supplies 49 row vectors. One learned filter per class.
    z = P @ K.T
    sites = z.argmax(axis=1)
    scores = z.max(axis=1)
    prob = np.exp(scores - scores.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    ds = (prob - np.eye(2)[y]) / len(y)
    patches = P[np.arange(len(y))[:, None], sites]
    grad = (patches * ds[..., None]).sum(axis=0)
    return prob, grad


if __name__ == "__main__":
    train = bars([(4, 4)])
    test = bars([(i, j) for i in range(2, 7) for j in range(2, 7)
                 if (i, j) != (4, 4)])
    K = np.random.default_rng(6).uniform(.03, .07, (2, 9))
    for step in range(200):
        _, grad = forward(*train, K)
        K -= .3 * grad
    prob, _ = forward(*test, K)
    correct = (prob.argmax(axis=1) == test[1]).sum()
    print("Filters", K.reshape(2, 3, 3).round(2))
    print("Held-out translations", correct, "/", len(prob))
    assert correct == 48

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
