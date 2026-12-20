# SPDX-License-Identifier: MIT
"""Lab 21. Contrastive pairing with an intentionally misleading photo tag."""
import numpy as np

def objective(scores):
    rows = np.arange(len(scores))
    # Consecutive pairs (0, 1), (2, 3), ... are views of the same file.
    partners = rows.reshape(-1, 2)[:, ::-1].ravel()
    logits = scores.copy()
    np.fill_diagonal(logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = weights / weights.sum(axis=1, keepdims=True)
    losses = -np.log(probs[rows, partners])
    grad = probs.copy()
    grad[rows, partners] -= 1
    return losses, grad

# Four rows of two features. Each row serves as query and candidate.
birds = np.eye(2)[[0, 0, 1, 1]]
original = birds @ birds.T / .5
losses, ds = objective(original)
assert np.isclose(np.exp(-losses[0]), .787, atol=.0005)
assert np.allclose(np.exp(-objective(np.ones((16, 16)))[0]), 1/15)
h = 1e-5
for axis in range(2):
    step = np.zeros_like(birds)
    step[0, axis] = h
    plus = objective((birds+step) @ (birds+step).T / .5)[0]
    minus = objective((birds-step) @ (birds-step).T / .5)[0]
    slopes = (plus-minus)/(2*h)
    assert np.isclose(slopes[0], [-.426, .426][axis], atol=.0005)
    # The transpose adds the losses in which the moving row is a candidate.
    assert np.isclose(slopes.sum(), ((ds + ds.T) @ birds / .5)[0, axis])
pair = np.zeros_like(original)
pair[0, 1] = pair[1, 0] = h
both = (objective(original+pair)[0].sum()-objective(original-pair)[0].sum())/(2*h)
assert np.isclose(both, -.426, atol=.0005)
views = np.column_stack([birds, birds])
for_view = {"bird": slice(0, 2), "tag": slice(2, 4)}
for swapped in (False, True):
    if swapped:
        views[[1, 3], 2:] = views[[3, 1], 2:]
    for name, columns in for_view.items():
        features = views[:, columns]
        scores = features @ features.T / .5
        loss, grad = objective(scores)
        expected = np.log1p(2*np.exp(-2)) + 2*(swapped and name == 'tag')
        assert np.allclose(loss, expected)
        assert f"{loss.mean():.3f}" == ("2.240" if swapped and name == "tag" else "0.240")
        step = np.zeros_like(scores)
        step[0, 1] = 1e-5
        numerical = (objective(scores+step)[0][0]-objective(scores-step)[0][0])/2e-5
        assert np.isclose(numerical, grad[0, 1])
        print(f'{name}, swapped={swapped}: {loss.mean():.3f}')
# A damaged crop can also break the bird match.
views[1, :2] = views[2, :2]
features = views[:, :2]
assert objective(features @ features.T / .5)[0][0] > 1
assert np.allclose(objective(np.ones((4, 4)))[0], np.log(3))
