# SPDX-License-Identifier: MIT
"""Lab 03. Compare a perceptron, a feature map, and a continuous delta update.

Try: Add print(order, and_pass) just after the loop computes and_pass.
Which of the 24 row orders need 11 passes for AND?
"""

from itertools import permutations

import numpy as np


def train(X, y, epochs=25):
    # Append a constant feature so the last weight is the bias.
    X = np.column_stack((X, np.ones(len(X))))
    theta = np.zeros(X.shape[1])
    history = []
    corrections = 0
    for epoch in range(1, epochs + 1):
        updates = 0
        for x, t in zip(X, y):
            if t * (theta @ x) <= 0:
                theta += t * x
                updates += 1
        corrections += updates
        history.append(theta.copy())
        if updates == 0:
            return theta, epoch, history, corrections
    return theta, None, history, corrections


if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    lifted = np.column_stack((X, X[:, 0] * X[:, 1]))
    both = np.array([-1, -1, -1, 1])
    xor = np.array([-1, 1, 1, -1])
    for name, features, y, possible in [
        ("AND", X, both, True),
        ("XOR", X, xor, False),
        ("XOR plus product", lifted, xor, True),
    ]:
        theta, epoch, history, corrections = train(features, y)
        print(name, theta, "first clean pass", epoch)
        assert (epoch is not None) == possible, f"{epoch=}"
        if name == "AND":
            print(f"AND corrections: {corrections}")
            assert corrections == 18, f"{corrections=}"
            # Include the bias coordinate when measuring the radius and margin.
            U = np.column_stack((X, np.ones(len(X))))
            separator = np.array([2, 2, -3])
            q = separator / np.linalg.norm(separator)
            R = np.linalg.norm(U, axis=1).max()
            gamma = np.min(both * (U @ q))
            assert gamma > 0, f"{gamma=}"
            bound = (R / gamma) ** 2
            assert np.isclose(bound, 51), f"{bound=}"
            assert corrections <= bound, f"{corrections=}, {bound=}"
            assert epoch == 9, f"{epoch=}"
            assert np.array_equal(theta, [3, 2, -4]), f"{theta=}"
        elif name == "XOR":
            for epoch_number, row in enumerate(history, start=1):
                assert not row.any(), f"XOR weights after pass {epoch_number}: {row}"
        else:
            assert epoch == 12, f"{epoch=}"
            assert np.array_equal(theta, [2, 2, -5, -1]), f"{theta=}"
            learned = np.sign(lifted @ theta[:-1] + theta[-1])
            hand = np.sign(X[:, 0] + X[:, 1] - 2 * X[:, 0] * X[:, 1] - 0.5)
            print("XOR signs, learned and hand-picked:", learned, hand)
            assert np.array_equal(learned, hand), f"{learned=}"
        if possible:
            signed_scores = y * (features @ theta[:-1] + theta[-1])
            assert np.all(signed_scores > 0), f"{name}: {signed_scores=}"

    # Hold each order fixed for all passes through the four rows.
    passes = set()
    for order in permutations(range(4)):
        rows = list(order)
        and_weights, and_pass, _, _ = train(X[rows], both[rows])
        if order == (0, 2, 1, 3):
            assert np.array_equal(and_weights, [2, 3, -4]), f"{and_weights=}"
        assert and_pass is not None, f"AND failed for {order}"
        passes.add(and_pass)
        assert train(X[rows], xor[rows])[1] is None, f"XOR clean pass for {order}"
        assert train(lifted[rows], xor[rows])[1] is not None, f"lifted XOR failed for {order}"
    assert passes == {9, 10, 11}, f"AND pass counts {passes}"
    print("AND clean passes over all row orders:", sorted(passes))

    x = np.array([2.0, 1.0, 1.0])
    theta = np.array([0.1, 0.0, 0.0])

    def loss(th):
        return 0.5 * (th @ x - 1.0) ** 2

    grad = (theta @ x - 1.0) * x
    eps = 1e-5
    numeric = [
        (loss(theta + eps * d) - loss(theta - eps * d)) / (2 * eps)
        for d in np.eye(len(x))
    ]
    assert np.allclose(numeric, grad), f"{numeric=}"
    print(f"Start: score {theta @ x:.2f}, loss {loss(theta):.4f}")
    assert np.isclose(theta @ x, 0.2), f"{theta @ x=}"
    assert np.isclose(loss(theta), 0.32), f"{loss(theta)=}"
    for eta in [0.1, 0.4]:
        updated = theta - eta * grad
        if eta == 0.1:
            assert np.allclose(updated, [0.26, 0.08, 0.08]), f"{updated=}"
            assert np.isclose(updated @ x, 0.68), f"{updated @ x=}"
        print(
            f"Step {eta}: weights {updated.round(3)}, score {updated @ x:.2f}, loss {loss(updated):.4f}"
        )
    assert np.isclose(loss(theta - 0.1 * grad), 0.0512), f"{loss(theta - 0.1 * grad)=}"
    assert np.isclose(loss(theta - 0.4 * grad), 0.6272), f"{loss(theta - 0.4 * grad)=}"
    assert loss(
        theta - 0.4 * grad
    ) > loss(theta), f"{loss(theta - 0.4 * grad)=}"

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
