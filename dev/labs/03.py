# SPDX-License-Identifier: MIT
"""Lab 03. Compare a perceptron, a feature map, and a continuous delta update.

Try: In the loop over row orders, add print(order, and_pass) just after
the train() call that returns and_pass.
Which of the 24 row orders need 11 passes for AND?
"""

from itertools import permutations

import numpy as np


def train(X, y, epochs=25):
    """Run the perceptron on rows X with labels y in {-1, +1}."""
    # Append a constant 1 so the last entry of theta is the bias b.
    U = np.column_stack((X, np.ones(len(X))))
    theta = np.zeros(U.shape[1])
    history = []
    fixes = np.zeros(len(U), dtype=int)  # corrections made at each row
    last_fix = None  # pass that made the last correction
    steps = []  # (pass, row, theta after the correction) for each correction
    for epoch in range(1, epochs + 1):
        updates = 0
        for i, (u, label) in enumerate(zip(U, y)):
            if label * (theta @ u) <= 0:  # a mistake or a tie
                theta += label * u
                fixes[i] += 1
                updates += 1
                steps.append((epoch, i, theta.copy()))
        if updates:
            last_fix = epoch
        history.append(theta.copy())
        if updates == 0:
            return theta, epoch, history, fixes, last_fix, steps
    return theta, None, history, fixes, last_fix, steps


def least_squares(X, y):
    """Fit theta to minimize half the squared miss over all rows at once."""
    U = np.column_stack((X, np.ones(len(X))))
    return np.linalg.lstsq(U, y, rcond=None)[0]


if __name__ == "__main__":
    # Rows in the order (x1, x2) = (0,0), (0,1), (1,0), (1,1).
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    lifted = np.column_stack((X, X[:, 0] * X[:, 1]))
    both = np.array([-1, -1, -1, 1])
    xor = np.array([-1, 1, 1, -1])
    for name, features, y, possible in [
        ("AND", X, both, True),
        ("XOR", X, xor, False),
        ("XOR plus product", lifted, xor, True),
    ]:
        theta, epoch, history, fixes, last_fix, steps = train(features, y)
        print(name, theta, "first clean pass", epoch)
        assert (epoch is not None) == possible, f"{epoch=}"
        if name == "AND":
            corrections = fixes.sum()
            print(
                f"AND corrections: {corrections}, per row {fixes}, last on pass {last_fix}"
            )
            assert corrections == 18, f"{corrections=}"
            # Opening table: state after pass 1 and pass 2.
            assert np.array_equal(history[0], [1, 1, 0]), f"{history[0]=}"
            assert np.array_equal(history[1], [2, 1, -1]), f"{history[1]=}"
            # Empty belt, beam 2 alone, beam 1 alone, wide package.
            assert np.array_equal(fixes, [2, 5, 4, 7]), f"{fixes=}"
            assert last_fix == 8 and epoch == 9, f"{last_fix=}, {epoch=}"
            # Rows corrected on each pass: 0 empty, 1 beam 2, 2 beam 1, 3 wide.
            schedule = {
                p: [i for e, i, _ in steps if e == p] for p in range(1, last_fix + 1)
            }
            print("AND rows corrected per pass:", schedule)
            assert schedule == {
                1: [0, 3],
                2: [0, 1, 3],
                3: [1, 2, 3],
                4: [2, 3],
                5: [1, 3],
                6: [1, 2, 3],
                7: [2, 3],
                8: [1],
            }, f"{schedule=}"
            # After pass 7 the two beams have equal weights; pass 8 breaks the tie.
            assert np.array_equal(history[6], [3, 3, -3]), f"{history[6]=}"
            # Include the bias coordinate when measuring the radius and margin.
            U = np.column_stack((X, np.ones(len(X))))
            separator = np.array([2, 2, -3])
            q = separator / np.linalg.norm(separator)
            R = np.linalg.norm(U, axis=1).max()
            gamma = np.min(both * (U @ q))
            assert np.isclose(R, np.sqrt(3)), f"{R=}"
            assert np.isclose(gamma, 1 / np.sqrt(17)), f"{gamma=}"
            bound = (R / gamma) ** 2
            print(f"Mistake bound (R/gamma)^2 = {bound:.0f}")
            assert np.isclose(bound, 51), f"{bound=}"
            assert corrections <= bound, f"{corrections=}, {bound=}"
            assert np.array_equal(theta, [3, 2, -4]), f"{theta=}"
            # The loop stops at a smaller margin than the (2, 2, -3) separator.
            stop_margin = np.min(both * (U @ theta)) / np.linalg.norm(theta)
            print(f"Margin of the learned weights: {stop_margin:.3f}, of q: {gamma:.3f}")
            assert np.isclose(stop_margin, 1 / np.sqrt(29)), f"{stop_margin=}"
        elif name == "XOR":
            for epoch_number, row in enumerate(history, start=1):
                assert not row.any(), f"XOR weights after pass {epoch_number}: {row}"
            # Pass 1 corrects every row and cycles through four states.
            cycle = [t.astype(int).tolist() for e, _, t in steps if e == 1]
            print("XOR weights after each pass-1 correction:", cycle)
            assert cycle == [[0, 0, -1], [0, 1, 0], [1, 1, 1], [0, 0, 0]], f"{cycle=}"
        else:
            assert epoch == 12, f"{epoch=}"
            assert np.array_equal(theta, [2, 2, -5, -1]), f"{theta=}"
            learned = lifted @ theta[:-1] + theta[-1]
            hand = X[:, 0] + X[:, 1] - 2 * X[:, 0] * X[:, 1] - 0.5
            print("XOR scores, learned and hand-picked:", learned, hand)
            assert np.array_equal(learned, [-1, 1, 1, -2]), f"{learned=}"
            assert np.array_equal(hand, [-0.5, 0.5, 0.5, -0.5]), f"{hand=}"
            assert np.array_equal(np.sign(learned), np.sign(hand)), f"{learned=}"
        if possible:
            signed_scores = y * (features @ theta[:-1] + theta[-1])
            assert np.all(signed_scores > 0), f"{name}: {signed_scores=}"

    # Hold each order fixed for all passes through the four rows.
    passes = set()
    first_smaller = 0  # orders where the first-visited narrow case ends lower
    first_larger = 0  # orders where it ends higher
    equal = 0  # orders where the two beams end with equal weights
    for order in permutations(range(4)):
        rows = list(order)
        and_weights, and_pass, *_ = train(X[rows], both[rows])
        if order == (0, 2, 1, 3):  # the opening order with the narrow cases swapped
            assert np.array_equal(and_weights, [2, 3, -4]), f"{and_weights=}"
        # Row 1 is beam 2 alone, row 2 beam 1 alone; theta[0] is beam 1's weight.
        first_beam = 1 if order.index(2) < order.index(1) else 2
        if and_weights[first_beam - 1] < and_weights[2 - first_beam]:
            first_smaller += 1
        elif and_weights[first_beam - 1] > and_weights[2 - first_beam]:
            first_larger += 1
        else:
            equal += 1
        assert and_pass is not None, f"AND failed for {order}"
        passes.add(and_pass)
        assert train(X[rows], xor[rows])[1] is None, f"XOR clean pass for {order}"
        assert (
            train(lifted[rows], xor[rows])[1] is not None
        ), f"lifted XOR failed for {order}"
    assert passes == {9, 10, 11}, f"AND pass counts {passes}"
    print("AND clean passes over all row orders:", sorted(passes))
    assert (first_smaller, first_larger, equal) == (16, 8, 0), (
        f"{first_smaller=}, {first_larger=}, {equal=}"
    )
    print(
        "Orders where the first-visited narrow beam ends lower, higher, equal:",
        first_smaller,
        first_larger,
        equal,
    )

    # Least squares fits scores to the +-1 labels used as numbers.
    and_fit = least_squares(X, both)
    xor_fit = least_squares(X, xor)
    print("Least squares AND:", and_fit.round(4) + 0.0, "XOR:", xor_fit.round(4) + 0.0)
    assert np.allclose(and_fit, [1, 1, -1.5]), f"{and_fit=}"
    assert np.allclose(xor_fit, 0), f"{xor_fit=}"
    # Add an oversized crate that reads 3 on each beam, label +1.
    crate_X = np.vstack((X, [3, 3]))
    crate_y = np.append(both, 1)
    crate_fit = least_squares(crate_X, crate_y)
    wide_score = crate_fit @ [1, 1, 1]
    print(
        "Least squares with crate:",
        crate_fit.round(4),
        f"wide package score {wide_score:.2f}",
    )
    assert np.allclose(crate_fit, [4 / 11, 4 / 11, -51 / 55]), f"{crate_fit=}"
    assert np.isclose(wide_score, -0.2), f"{wide_score=}"
    # The crate is visited last, after the four belt cases.
    crate_theta, crate_pass, _, crate_fixes, _, _ = train(crate_X, crate_y)
    print("Perceptron, crate visited last:", crate_theta, "clean pass", crate_pass)
    assert np.array_equal(crate_theta, [3, 2, -4]), f"{crate_theta=}"
    assert crate_pass == 9 and crate_fixes[-1] == 0, f"{crate_pass=}, {crate_fixes=}"

    # One delta-rule step on a row with graded readings.
    u = np.array([2.0, 1.0, 1.0])
    theta = np.array([0.1, 0.0, 0.0])

    def loss(th):
        return 0.5 * (th @ u - 1.0) ** 2

    grad = (theta @ u - 1.0) * u
    h = 1e-5
    numeric = [
        (loss(theta + h * e) - loss(theta - h * e)) / (2 * h) for e in np.eye(len(u))
    ]
    assert np.allclose(numeric, grad), f"{numeric=}"
    print(f"Start: score {theta @ u:.2f}, loss {loss(theta):.4f}")
    assert np.isclose(theta @ u, 0.2), f"{theta @ u=}"
    assert np.isclose(loss(theta), 0.32), f"{loss(theta)=}"
    for eta in [0.1, 0.4]:
        updated = theta - eta * grad
        if eta == 0.1:
            assert np.allclose(updated, [0.26, 0.08, 0.08]), f"{updated=}"
            assert np.isclose(updated @ u, 0.68), f"{updated @ u=}"
        else:
            assert np.isclose(updated @ u, 2.12), f"{updated @ u=}"
        print(
            f"Step {eta}: weights {updated.round(3)}, score {updated @ u:.2f}, loss {loss(updated):.4f}"
        )
    assert np.isclose(loss(theta - 0.1 * grad), 0.0512), f"{loss(theta - 0.1 * grad)=}"
    assert np.isclose(loss(theta - 0.4 * grad), 0.6272), f"{loss(theta - 0.4 * grad)=}"
    assert loss(theta - 0.4 * grad) > loss(theta), f"{loss(theta - 0.4 * grad)=}"
    # A row scored 3 with target 1 is already right, yet the step lowers its score.
    too_right = np.array([1.5, 0.0, 0.0])
    assert np.isclose(too_right @ u, 3.0), f"{too_right @ u=}"
    assert np.isclose(loss(too_right), 2.0), f"{loss(too_right)=}"
    assert (too_right - 0.1 * (too_right @ u - 1.0) * u) @ u < too_right @ u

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
