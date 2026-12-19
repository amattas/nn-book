"""Exact writes, cross-talk and a filter gradient."""
import numpy as np

def write(S, k, v, beta=1., alpha=1.):
    base = alpha*S
    return base + beta*np.outer(v-base@k, k)

a = np.array([1., 0.])
S = write(np.zeros((1, 2)), a, np.array([2.]))
for cosine in [0., .6, 1.]:
    b = np.array([cosine, np.sqrt(1-cosine**2)])
    new = write(S, b, np.array([5.]))
    print("cosine", cosine, "old and new reads", new@a, new@b)
    assert np.allclose(new@b, 5)
    assert np.allclose(new@a, 2+(5-2*cosine)*cosine)

def filter_end(x):
    h = 0.
    for u in x:
        h = .5*h + u
    return h

x = np.arange(4.)
dx = np.array([1e-5, 0., 0., 0.])
slope = (filter_end(x+dx)-filter_end(x-dx))/(2*dx[0])
print("impulse derivative", slope)
assert np.isclose(slope, .5**3)
