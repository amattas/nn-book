"""Contrastive pairing with an intentionally misleading photo tag."""
import numpy as np

def objective(scores):
    rows = np.arange(len(scores))
    partners = rows ^ 1
    logits = scores.copy()
    np.fill_diagonal(logits, -np.inf)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = weights / weights.sum(axis=1, keepdims=True)
    losses = -np.log(probs[rows, partners])
    grad = probs.copy()
    grad[rows, partners] -= 1
    return losses, grad

birds = np.eye(2)[[0, 0, 1, 1]]
tags = birds.copy()
for swapped in (False, True):
    if swapped:
        tags[[1, 3]] = tags[[3, 1]]
    for name, features in [('bird', birds), ('tag', tags)]:
        scores = features @ features.T / .5
        loss, grad = objective(scores)
        expected = np.log1p(2*np.exp(-2)) + 2*(swapped and name == 'tag')
        assert np.allclose(loss, expected) and abs(loss.mean()-round(expected, 2)) < .0005
        step = np.zeros_like(scores)
        step[0, 1] = 1e-5
        numerical = (objective(scores+step)[0][0]-objective(scores-step)[0][0])/2e-5
        assert np.isclose(numerical, grad[0, 1])
        print(f'{name}, swapped={swapped}: {loss.mean():.3f}')
assert np.allclose(objective(np.ones((4, 4)))[0], np.log(3))
