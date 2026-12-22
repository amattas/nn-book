# SPDX-License-Identifier: MIT
"""Lab 22. Contrastive pairing with an intentionally misleading timestamp.

Try: Set TEMPERATURE to 1. How much does the swapped timestamp cost now?
"""
import numpy as np

TEMPERATURE = 0.5


def objective(scores):
    rows = np.arange(len(scores))
    # Consecutive pairs (0, 1), (2, 3), ... are views of the same file. Rows 0,1,2,3 get partners 1,0,3,2.
    partners = rows.reshape(-1, 2)[:, ::-1].ravel()
    logits = scores.copy()
    np.fill_diagonal(logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = weights / weights.sum(axis=1, keepdims=True)
    losses = -np.log(probs[rows, partners])
    grad = probs.copy()
    grad[rows, partners] -= 1
    return losses, grad


# Four unit rows of two features: two finch views, then two gull views.
birds = np.eye(2)[[0, 0, 1, 1]]
original = birds @ birds.T / TEMPERATURE
losses, ds = objective(original)
partner = np.exp(-losses[0])
print(f"partner probability {partner:.3f}, loss {losses[0]:.3f}")
if TEMPERATURE == 0.5:
    assert np.isclose(partner, 0.787, atol=0.0005), partner
uniform = np.exp(-objective(np.ones((16, 16)))[0])
assert np.allclose(uniform, 1 / 15), f"{uniform=}"

# Nudge the first finch view's features and compare with the formulas.
h = 1e-5
query_slope, full_slope = np.zeros(2), np.zeros(2)
for axis in range(2):
    step = np.zeros_like(birds)
    step[0, axis] = h
    plus = objective((birds + step) @ (birds + step).T / TEMPERATURE)[0]
    minus = objective((birds - step) @ (birds - step).T / TEMPERATURE)[0]
    slopes = (plus - minus) / (2 * h)
    query_slope[axis], full_slope[axis] = slopes[0], slopes.sum()
    assert np.isclose(slopes[0], (ds @ birds / TEMPERATURE)[0, axis]), slopes
    # The transpose adds the losses in which the moving row is a candidate.
    assert np.isclose(
        slopes.sum(), ((ds + ds.T) @ birds / TEMPERATURE)[0, axis]
    ), slopes.sum()
print(f"query slope {np.round(query_slope, 3)}, full slope {np.round(full_slope, 3)}")
if TEMPERATURE == 0.5:
    assert np.allclose(query_slope, [-0.426, 0.426], atol=0.0005), query_slope
    assert np.allclose(full_slope, [-0.852, 0.852], atol=0.0005), full_slope
# First coordinates: query (p-1)/tau, full 2(p-1)/tau; the score slope below is 2(p-1).
assert np.isclose(query_slope[0], (partner - 1) / TEMPERATURE), query_slope
assert np.isclose(full_slope[0], 2 * (partner - 1) / TEMPERATURE), full_slope

# Nudge the scores S01 and S10 together.
pair = np.zeros_like(original)
pair[0, 1] = pair[1, 0] = h
both = (objective(original + pair)[0].sum() - objective(original - pair)[0].sum()) / (
    2 * h
)
assert np.isclose(both, 2 * (partner - 1)), both
print(f"slope of the total loss along S01 and S10 {both:.3f}")

# One encoder reads the bird, the other the timestamp.
views = np.column_stack([birds, birds])
for_view = {"bird": slice(0, 2), "timestamp": slice(2, 4)}
for swapped in (False, True):
    if swapped:
        views[[1, 3], 2:] = views[[3, 1], 2:]
    for name, columns in for_view.items():
        features = views[:, columns]
        scores = features @ features.T / TEMPERATURE
        loss, grad = objective(scores)
        print(f"{name}, swapped={swapped}: {loss.mean():.3f}")
        expected = np.log1p(2 * np.exp(-1 / TEMPERATURE))
        if swapped and name == "timestamp":
            expected += 1 / TEMPERATURE
        assert np.allclose(loss, expected), loss
        if TEMPERATURE == 0.5:
            printed = "2.240" if swapped and name == "timestamp" else "0.240"
            assert (
                f"{loss.mean():.3f}" == printed
            ), f"{name=}, {swapped=}, {loss.mean()=}"
        step = np.zeros_like(scores)
        step[0, 1] = 1e-5
        numerical = (
            objective(scores + step)[0][0] - objective(scores - step)[0][0]
        ) / 2e-5
        assert np.isclose(numerical, grad[0, 1]), (numerical, grad[0, 1])

# Collapse: agreement alone cannot tell a constant encoder from the bird encoder.
constant = np.eye(2)[[0, 0, 0, 0]]
for name, features in (("bird", birds), ("constant", constant)):
    agreement = (features[[0, 2]] * features[[1, 3]]).sum(axis=1).mean()
    contrast = objective(features @ features.T / TEMPERATURE)[0].mean()
    spread = features.std(axis=0)
    print(
        f"{name}: agreement {agreement:.0f}, contrastive loss {contrast:.3f}, spread {spread}"
    )
    assert agreement == 1, agreement
assert np.isclose(contrast, np.log(3)), contrast
assert np.allclose(birds.std(axis=0), 0.5) and np.allclose(constant.std(axis=0), 0)

# The sky-only crop: the partner shows no finch and its features match a gull's.
sky = views[:, :2].copy()
sky[1] = sky[2]
damaged = objective(sky @ sky.T / TEMPERATURE)[0][0]
assert np.isclose(damaged, np.log(3)), damaged
print(f"sky-only partner loss {damaged:.3f}")
tied_losses = objective(np.ones((4, 4)))[0]
assert np.allclose(tied_losses, np.log(3)), f"{tied_losses=}"

# A linear probe: two labeled finch views and two labeled gull views.
# Score = w . features with w = finch mean minus gull mean; positive means finch.
labels = np.array([1, 1, 0, 0])
new_species = np.array([1, 1, 0, 0])  # two new finch photos, then two new gull photos
new_stamp = np.eye(2)[[0, 1, 0, 1]]  # their timestamps no longer follow the species
new_features = {"bird": np.eye(2)[[0, 0, 1, 1]], "timestamp": new_stamp}
for name, columns in for_view.items():
    train = np.column_stack([birds, birds])[:, columns]
    w = train[labels == 1].mean(axis=0) - train[labels == 0].mean(axis=0)
    assert np.all((train @ w > 0) == labels), name
    correct = int(((new_features[name] @ w > 0) == new_species).sum())
    print(f"{name} probe: {correct} of 4 new photos")
    assert correct == (4 if name == "bird" else 2), (name, correct)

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
