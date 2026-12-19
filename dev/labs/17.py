"""17. Learning from sound and speech. Column zero holds the CTC blank."""
from itertools import product

import numpy as np


def collapse(path):
    return tuple(k for t, k in enumerate(path) if k and (t == 0 or k != path[t-1]))


def forward(p, target):
    """Return prefix masses and final probability for at least one frame."""
    z = np.zeros(2 * len(target) + 1, dtype=int)
    z[1::2] = target
    a = np.zeros((len(p), len(z)))
    a[0, :2] = p[0, z[:2]]
    for t in range(1, len(p)):
        for s, k in enumerate(z):
            mass = a[t-1, s]
            if s >= 1:
                mass += a[t-1, s-1]
            if s >= 2 and k != 0 and k != z[s-2]:
                mass += a[t-1, s-2]
            a[t, s] = p[t, k] * mass
    return a, a[-1, -2:].sum()


def loss(logits):
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return -np.log(forward(p / p.sum(axis=1, keepdims=True), (1,))[1])


p = np.tile([.6, .4], (3, 1))
assert collapse(p.argmax(axis=1)) == ()
assert collapse((1, 1, 0)) == (1,) and collapse((1, 0, 1)) == (1, 1)
a, prob = forward(p, (1,))
assert np.allclose(a, [[.6, .4, 0], [.36, .4, .24], [.216, .304, .384]])
scores = [forward(p, (1,) * n)[1] for n in range(3)]
assert np.allclose(scores, [.216, .688, .096])
assert np.isclose(sum(scores), 1)
print("empty, A, AA:", np.round(scores, 3))

# Check every reachable transcript, including a direct jump from A to B.
q = np.array([[.3, .5, .2], [.1, .3, .6], [.6, .2, .2]])
totals = {}
for path in product(range(q.shape[1]), repeat=len(q)):
    y = collapse(path)
    totals[y] = totals.get(y, 0.) + np.prod(q[np.arange(len(q)), path])
assert np.isclose(sum(totals.values()), 1)
for y, mass in totals.items():
    assert np.isclose(forward(q, y)[1], mass)
assert np.isclose(forward(q[:2], (1, 2))[1], .30)
assert forward(q[:2], (1, 1))[1] == 0

# Every path with A in the middle collapses to A in this two-column example.
grad = .4 - .4 / prob
delta = np.zeros_like(p)
delta[1, 1] = h = 1e-5
numeric = (loss(np.log(p) + delta) - loss(np.log(p) - delta)) / (2 * h)
assert np.isclose(grad, numeric) and round(grad, 4) == -.1814
print(f"middle A gradient: {grad:.4f}")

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
