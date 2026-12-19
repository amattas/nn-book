"""Expected negative-sampling objective on a tiny weighted corpus."""
import numpy as np

words = ['cat', 'dog', 'bus', 'car']
contexts = ['eats', 'sleeps', 'moves', 'parks']
counts = np.array([[9, 7, 1, 1], [7, 9, 1, 1], [1, 1, 9, 7], [1, 1, 7, 9.]])
# One uniformly sampled negative per positive, averaged analytically.
neg = counts.sum(axis=1, keepdims=True) / len(contexts)
rng = np.random.default_rng(42)
E = rng.normal(0, .1, (4, 2))
U = rng.normal(0, .1, (4, 2))
def objective():
    S = E @ U.T
    return (counts*np.logaddexp(0, -S) + neg*np.logaddexp(0, S)).sum()/counts.sum()

before = objective()
for _ in range(1000):
    S = E @ U.T
    G = ((counts+neg)/(1+np.exp(-S))-counts)/counts.sum()
    E, U = E - .5*(G @ U), U - .5*(G.T @ E)
unit = E/np.linalg.norm(E, axis=1, keepdims=True)
similarity = unit @ unit.T
print('loss', before, objective())
print(words)
print(similarity.round(3))
assert objective() < before
assert similarity[0, 1] > similarity[0, 2] + .5
assert similarity[2, 3] > similarity[2, 0] + .5
