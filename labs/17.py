"""Shared graph convolution, finite differences and a relabeling test."""
import numpy as np


def normalize(a):
    a = a + np.eye(len(a))
    d = a.sum(axis=1)**(-.5)
    return d[:, None] * a * d[None, :]


a = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
x = np.array([[1.], [0.], [2.]])
s = normalize(a)
m = s @ x
w = 1.
p = np.eye(3)[[2, 0, 1]]
assert np.allclose(normalize(p @ a @ p.T) @ (p @ x), p @ m)
print("aggregated features", m.ravel())


def loss(w):
    return .5 * (m[1, 0] * w - 1)**2


def grad(w):
    return m[1, 0] * (m[1, 0] * w - 1)


eps = 1e-5
print("gradient", grad(w))
assert np.isclose(grad(w), (loss(w+eps)-loss(w-eps))/(2*eps))
for _ in range(20):
    w -= .3 * grad(w)
print("weight and predictions", w, (m*w).ravel())
assert loss(w) < 1e-10

# Compare a 6-cycle to disconnected triangles with constant input.
cycle = np.roll(np.eye(6), 1, axis=0)
tri = np.kron(np.eye(2), np.ones((3, 3))) - np.eye(6)
u = np.ones((6, 1))
assert np.allclose(normalize(cycle+cycle.T) @ u, normalize(tri) @ u)
