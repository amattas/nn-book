"""Recover the principal line by differentiating a tied autoencoder."""
import numpy as np

X = np.array([[2., 2.], [-2., -2.], [1., -1.], [-1., 1.]])
v = np.array([1., 1.])/np.sqrt(2)
def train(w):
    for _ in range(200):
        h = X @ w
        err = np.outer(h, w) - X
        direct = err.T @ h
        via_code = X.T @ (err @ w)
        w = w - .05*(direct + via_code)/len(X)
    err = np.outer(X @ w, w) - X
    loss = (err**2).sum()/(2*len(X))
    print('w', w, 'alignment', abs(w @ v), 'loss', loss)
    return loss

assert np.isclose(train(np.array([.2, .1])), .5)
assert np.isclose(train(np.zeros(2)), 2.5)
