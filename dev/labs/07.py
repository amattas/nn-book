# SPDX-License-Identifier: MIT
"""Lab 07. Learn 3 by 3 templates, holding out translated bars for the test.

Try: Compare the column sums of the vertical filter with the missed bar positions.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def bars(centers, dense=False, pad=0):
    images, labels = [], []
    for i, j in centers:
        for cls in (0, 1):
            a = np.zeros((9, 9))
            if cls == 0:
                a[i - 1 : i + 2, j] = 1
            else:
                a[i, j - 1 : j + 2] = 1
            images.append(a)
            labels.append(cls)
    if dense:
        return np.array(images).reshape(len(images), 1, 81), np.array(labels)
    # A ring of zeros lets a window start one square outside the picture.
    images = np.pad(np.array(images), ((0, 0), (pad, pad), (pad, pad)))
    sites = (9 + 2 * pad - 3 + 1) ** 2
    return sliding_window_view(images, (3, 3), axis=(1, 2)).reshape(
        len(images), sites, 9
    ), np.array(labels)


def forward_backward(P, y, K):
    # P has shape (examples, 49 sites, 9 pixels), or one 81-pixel site.
    # One learned filter per class. Sites has shape (examples, 2).
    z = P @ K.T
    sites = z.argmax(axis=1)
    scores = z.max(axis=1)
    prob = np.exp(scores - scores.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    ds = (prob - np.eye(2)[y]) / len(y)
    # sites has shape (batch, classes). Gather one winning nine-pixel
    # patch for each class of each image, giving (batch, classes, 9).
    patches = P[np.arange(len(y))[:, None], sites]
    grad = (patches * ds[..., None]).sum(axis=0)
    return prob, grad


def worked_example():
    # The chapter's hand-worked filter: rows of K subtract left from right.
    X = np.array([[1.0, 3, 3], [0, 2, 2], [1, 1, 1]])
    K = np.array([[-1.0, 1], [-1, 1]])
    windows = sliding_window_view(X, (2, 2))  # (2, 2) sites, each 2 by 2
    z = np.einsum("ijuv,uv->ij", windows, K)
    delta = z  # Loss 0.5 * sum(z**2) has slope z at each score.
    grad_K = np.einsum("ij,ijuv->uv", delta, windows)
    grad_X = np.zeros_like(X)
    for i, j in np.ndindex(z.shape):
        grad_X[i : i + 2, j : j + 2] += delta[i, j] * K
    print("Worked scores", z.tolist(), "loss", 0.5 * (z**2).sum())
    print("Filter gradient", grad_K.tolist(), "bias gradient", delta.sum())
    print("Center-pixel gradient", grad_X[1, 1])
    assert z.tolist() == [[4, 0], [2, 0]], f"{z=}"
    assert 0.5 * (z**2).sum() == 10, f"{z=}"
    assert grad_K.tolist() == [[4, 16], [2, 10]], f"{grad_K=}"
    assert delta.sum() == 6, f"{delta.sum()=}"
    assert grad_X[1, 1] == 6, f"{grad_X=}"


if __name__ == "__main__":
    worked_example()
    train = bars([(4, 4)])
    centers = [(i, j) for i in range(2, 7) for j in range(2, 7) if (i, j) != (4, 4)]
    test = bars(centers)
    K = np.random.default_rng(6).uniform(0.03, 0.07, (2, 9))

    # Compare the routed gradient with small changes in the training loss.
    def loss(filters):
        probs, _ = forward_backward(*train, filters)
        return -np.log(probs.diagonal()).mean()

    # The centered difference is valid here because no two windows tie.
    start = np.sort(train[0] @ K.T, axis=1)
    assert (start[:, -1] - start[:, -2]).min() > 1e-4, "tied windows at start"
    _, grad = forward_backward(*train, K)
    for idx in np.ndindex(K.shape):
        delta = np.zeros_like(K)
        delta[idx] = 1e-6
        numeric = (loss(K + delta) - loss(K - delta)) / 2e-6
        assert np.isclose(grad[idx], numeric, atol=1e-8), f"{grad[idx]=}"
    # All-ones filters give three tied windows. The vertical filter's
    # middle-right weight lines up with the bar only in the leftmost tie.
    patch, label = train[0][:1], train[1][:1]

    def vertical_loss(filters):
        return -np.log(forward_backward(patch, label, filters)[0][0, 0])

    tied = np.ones_like(K)
    tie_counts = (patch @ tied.T == 3).sum(axis=1).tolist()
    assert tie_counts == [[3, 3]], f"{tie_counts=}"
    direction = np.zeros_like(K)
    direction[0, 5] = 1e-6
    left = (vertical_loss(tied) - vertical_loss(tied - direction)) / 1e-6
    right = (vertical_loss(tied + direction) - vertical_loss(tied)) / 1e-6
    picked = forward_backward(patch, label, tied)[1][0, 5]
    print(f"Tie: left {left:.3f}, right {right:.3f}, first winner {picked:.3f}")
    assert np.isclose(picked, -0.5), f"{picked=}"
    assert np.isclose(left, 0, atol=1e-6), f"{left=}"
    assert np.isclose(picked, right, atol=1e-6), f"{picked=}"
    assert train[0].shape == (2, 49, 9), f"{train[0].shape=}"
    assert (train[0] @ K.T).shape == (2, 49, 2), f"{(train[0] @ K.T).shape=}"
    before = loss(K)
    assert np.isclose(before, 0.69698, atol=5e-6), f"{before=}"
    wrong_class_sites = set()
    for step in range(200):
        winners = (train[0] @ K.T).argmax(axis=1).diagonal()
        assert winners.tolist() == [23, 24], f"step {step}: winners {winners}"
        # On the upright image the horizontal filter's best window moves.
        wrong_class_sites.add(int((train[0][0] @ K[1]).argmax()))
        _, grad = forward_backward(*train, K)
        K -= 0.3 * grad
    assert np.isclose(loss(K), 0.02445, atol=5e-6), f"{loss(K)=}"
    final = forward_backward(*train, K)[0].diagonal()
    print("Correct-class probabilities", final.round(3))
    assert np.allclose(final, [0.976, 0.975], atol=5e-4), f"{final=}"
    prob, _ = forward_backward(*test, K)
    correct = (prob.argmax(axis=1) == test[1]).sum()
    print(f"Training cross-entropy {before:.5f} -> {loss(K):.5f}")
    assert loss(K) < before, f"{loss(K)=}"
    vertical, horizontal = K.reshape(2, 3, 3)
    print("Vertical-class filter", vertical.round(2), sep="\n")
    print("Horizontal-class filter", horizontal.round(2), sep="\n")
    assert np.allclose(vertical[:, 2], 1.70, atol=0.005), f"{vertical[:, 2]=}"
    assert np.abs(vertical[:, :2]).max() < 0.04, f"{vertical[:, :2]=}"
    assert vertical.sum(axis=0).argmax() == 2, f"{vertical.sum(axis=0).argmax()=}"
    assert horizontal.sum(axis=1).argmax() == 1, f"{horizontal.sum(axis=1).argmax()=}"
    assert np.allclose(horizontal[1], 1.8, atol=0.015), f"{horizontal[1]=}"
    print("Held-out translations", correct, "/", len(prob))
    assert correct == 48, f"{correct=}"
    reference = np.tile(forward_backward(*train, K)[0], (24, 1))
    max_change = np.max(np.abs(prob - reference))
    assert max_change < 0.001, f"{max_change=}"

    ring = [
        (i, j) for i in range(1, 8) for j in range(1, 8) if i in (1, 7) or j in (1, 7)
    ]
    border = bars(ring)
    prob, _ = forward_backward(*border, K)
    misses = np.flatnonzero(prob.argmax(axis=1) != border[1])
    print("Border translations", len(prob) - len(misses), "/", len(prob))
    assert len(prob) == 48, f"{len(prob)=}"
    assert len(misses) == 7, f"{len(misses)=}"
    for index in misses:
        assert index % 2 == 0, f"Unexpected horizontal miss at {ring[index // 2]}"
        assert ring[index // 2][1] == 1, f"Unexpected missed center {ring[index // 2]}"
    assert np.isclose(prob[0, 1], 0.80, atol=0.01), f"{prob[0, 1]=}"
    horizontal_at_corner = float(prob[0, 1])
    # The upright bar at (1, 1): no vertical window lines up, so a blank
    # window's 0 wins, while the horizontal filter still finds about 1.39.
    corner = (border[0][0] @ K.T).max(axis=0)
    assert np.allclose(corner, [0.0, 1.39], atol=0.005), f"{corner=}"
    assert np.allclose(horizontal[[0, 2]], -0.41, atol=0.02), f"{horizontal=}"
    # Its top and bottom rows fall evenly because the horizontal filter's
    # winner on the upright image visited windows at all three columns.
    print("Horizontal winners on the upright image", sorted(wrong_class_sites))
    assert {site % 7 for site in wrong_class_sites} == {2, 3, 4}, f"{wrong_class_sites=}"
    assert {site // 7 for site in wrong_class_sites} >= {2, 4}, f"{wrong_class_sites=}"

    # One ring of zeros: the window may start at column -1.
    padded = bars(ring, pad=1)
    assert padded[0].shape == (48, 81, 9), f"{padded[0].shape=}"
    prob, _ = forward_backward(*padded, K)
    padded_correct = (prob.argmax(axis=1) == padded[1]).sum()
    print("Border translations with padding", padded_correct, "/", len(prob))
    assert padded_correct == 48, f"{padded_correct=}"

    # Upright bars in column 0 need the window to start at column -2,
    # because the learned filter reads its right column. One ring is
    # not enough; two rings are.
    edge = np.zeros((7, 9, 9))
    for i in range(1, 8):
        edge[i - 1, i - 1 : i + 2, 0] = 1
    for pad, expected in ((1, 0), (2, 7)):
        rings = np.pad(edge, ((0, 0), (pad, pad), (pad, pad)))
        windows = sliding_window_view(rings, (3, 3), axis=(1, 2))
        best = (windows.reshape(7, -1, 9) @ K.T).max(axis=1)
        upright = int((best.argmax(axis=1) == 0).sum())
        assert upright == expected, f"{pad=}: {upright=}"

    # Baseline with independent weights at all 81 positions.
    dense_train = bars([(4, 4)], dense=True)
    dense_test = bars(centers, dense=True)
    dense = np.random.default_rng(6).uniform(0.03, 0.07, (2, 81))
    for step in range(200):
        _, grad = forward_backward(*dense_train, dense)
        dense -= 0.3 * grad
    probs, _ = forward_backward(*dense_test, dense)
    dense_correct = (probs.argmax(axis=1) == dense_test[1]).sum()
    print("Independent pixel weights", dense_correct, "/", len(probs))
    print("Horizontal confidence at (1, 1)", round(horizontal_at_corner, 3))
    assert dense_correct == 19, f"{dense_correct=}"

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
