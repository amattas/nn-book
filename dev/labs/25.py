# SPDX-License-Identifier: MIT
"""Lab 25. Sparse gate gradients, noise, balance and capacity.

Try: Set LARGE_STEP to .0005. Does the second score still cross the boundary?
"""
from math import erf, log, sqrt

import numpy as np

LARGE_STEP = 0.002
OUTPUTS = np.array([2.0, -1.0, 4.0])  # fixed scalar expert outputs


def gate(z, k, renorm=True):
    chosen = np.argsort(-z, kind="stable")[:k]
    active = np.zeros(len(z), dtype=bool)
    active[chosen] = True
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    weights = probs * active
    return weights / weights.sum() if renorm else weights


def loss(z, k, renorm):
    # Target 1
    y = gate(z, k, renorm) @ OUTPUTS
    return 0.5 * (y - 1) ** 2


def difference(scores, coordinate, step, k=2, renorm=True):
    delta = np.zeros_like(scores)
    delta[coordinate] = step
    return (loss(scores + delta, k, renorm) - loss(scores - delta, k, renorm)) / (
        2 * step
    )


# 1. Router slopes for top-two, top-one renormalized, top-one Switch style
z = np.log([3.0, 1.0, 0.5])
for k, renorm, want, expected in [
    (2, True, 0.140625, [0.75, 0.25, 0]),
    (1, True, 0.0, [1.0, 0, 0]),
    (1, False, 4 / 27, [2 / 3, 0, 0]),
]:
    weights = gate(z, k, renorm)
    assert np.allclose(weights, expected), f"{weights=}"
    grad = difference(z, 0, 1e-5, k, renorm)
    rule = "renormalized" if renorm else "original share"
    print(f"top-{k} {rule}, weights {weights.round(5)}, dL/dz[0] {grad:.6f}")
    assert np.isclose(grad, want), f"{grad=}, {want=}"

# Under the Switch rule a losing score also gets a slope
loser = difference(z, 1, 1e-5, k=1, renorm=False)
print(f"top-1 original share, losing score dL/dz[1] {loser:.6f}")
assert np.isclose(loser, -8 / 81), f"{loser=}"

# 2. Crossing the selection boundary
near = z.copy()
near[2] = -0.001
small = difference(near, 1, 0.0001)
large = difference(near, 1, LARGE_STEP)
print(f"second score, small and large steps: {small:.6f}, {large:.6f}")
assert np.isclose(small, -0.140625), f"{small=}"
shifted = near - np.array([0, LARGE_STEP, 0])  # the lower point of the estimate
crossed = np.flatnonzero(gate(shifted, 2)).tolist() != [0, 1]
print(f"step {LARGE_STEP} changes the winners: {crossed}")
if crossed:  # the winners change, so the estimate jumps
    assert large < -100, f"{large=}"
else:  # the step stays inside the gap
    assert np.isclose(large, -0.140625), f"{large=}"

# 3. Noisy scores: softplus(0) = log 2 scales each draw
scale = log(2)
for eps, winners, want in [
    ((0, 1, 0), [0, 1], [0.6, 0.4, 0]),
    ((0, 0, 1.5), [0, 2], [3 / (3 + sqrt(2)), 0, sqrt(2) / (3 + sqrt(2))]),
]:
    noisy = z + np.array(eps) * scale
    weights = gate(noisy, 2)
    answer = weights @ OUTPUTS
    print(
        f"noise {eps}: winners {np.flatnonzero(weights).tolist()}, "
        f"gate weights {weights.round(4)}, answer {answer:.4f}"
    )
    assert np.flatnonzero(weights).tolist() == winners, f"{weights=}"
    assert np.allclose(weights, want), f"{weights=}"
# Chance that redrawing only expert 3's noise lifts it past the runner-up
chance = 0.5 * (1 + erf((z[2] - z[1]) / scale / sqrt(2)))
print(f"chance expert 3 enters the top two: {chance:.4f}")
assert np.isclose(chance, 0.158655, atol=1e-6), f"{chance=}"


# 4. Queues and capacity
def check_queues(tokens, k, loads, cases):
    experts = len(loads)
    assert loads.sum() == tokens * k, f"{loads=}"
    for factor, want in cases:
        capacity = int(np.ceil(factor * tokens * k / experts))
        excess = (loads - capacity).clip(min=0).sum()
        print(
            f"top-{k}, factor {factor}, slots per expert {capacity}, overflow {excess}"
        )
        assert excess == want, f"{excess=}, {want=}"


loads = np.bincount([0, 0, 0, 0, 0, 1, 2, 3], minlength=4)
check_queues(8, 1, loads, [(1, 3), (1.25, 2), (1.5, 2), (2, 1), (2.1, 0), (2.5, 0)])
check_queues(4, 2, np.array([4, 2, 1, 1]), [(1, 2), (1.25, 1)])

# 5. Dispatch and combine tensors, filling slots in token order
choice = np.array([0, 1, 0, 0, 2, 0, 3, 0])  # top-one expert per token
T, E, C, d = 8, 4, 2, 2
x = np.arange(T * d, dtype=float).reshape(T, d)  # token features, T x d
gates = np.full(T, 0.5)  # illustrative gate weights
onehot = np.eye(E)[choice]  # T x E
position = np.cumsum(onehot, axis=0) * onehot - 1  # slot index, -1 if unused
dispatch = np.zeros((T, E, C))
kept = (position >= 0) & (position < C)
t, e = np.nonzero(kept)
dispatch[t, e, position[t, e].astype(int)] = 1  # T x E x C
buffer = np.einsum("tec,td->ecd", dispatch, x)  # E x C x d
expert_out = 10 * buffer  # stand-in experts
combine = dispatch * gates[:, None, None]  # T x E x C
y = x + np.einsum("tec,ecd->td", combine, expert_out)
dropped = np.flatnonzero(dispatch.sum(axis=(1, 2)) == 0)
print(
    f"dispatch {dispatch.shape}, buffer {buffer.shape}, dropped tokens {dropped.tolist()}"
)
assert buffer.shape == (E, C, d) and y.shape == (T, d)
assert dropped.tolist() == [3, 5, 7], f"{dropped=}"
assert np.array_equal(y[dropped], x[dropped])  # residual path only
assert np.bincount(choice, minlength=E).tolist() == loads.tolist()

# 6. Balance: Switch auxiliary cost and a DeepSeek-style bias step
f = loads / loads.sum()
cost = E * np.sum(f * f)
print(f"Switch cost with P = f: {cost:.2f}, slope in P {(E*f).tolist()}")
assert np.isclose(cost, 1.75) and np.allclose(E * f, [2.5, 0.5, 0.5, 0.5])
assert np.isclose(E * np.sum(f * np.full(E, 1 / E)), 1)
gamma = 0.001
bias = -gamma * np.sign(loads - loads.mean())
print(f"bias after one step: {bias.tolist()}")
assert np.allclose(bias, [-0.001, 0.001, 0.001, 0.001])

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
