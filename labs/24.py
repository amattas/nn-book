"""Sparse gate gradients and capacity. Run with Python 3 and NumPy."""
import numpy as np

def gate(z, k, renorm=True):
    chosen = np.argsort(-z, kind="stable")[:k]
    active = np.zeros(len(z), dtype=bool)
    active[chosen] = True
    probs = np.exp(z-z.max())
    probs /= probs.sum()
    weights = probs * active
    return weights / weights.sum() if renorm else weights

def loss(z, k, renorm):
    # Fixed scalar expert outputs; target 1
    y = gate(z, k, renorm) @ np.array([2., -1., 4.])
    return 0.5*(y-1)**2

z = np.log([3., 1., 0.5])
for k, renorm, want in [(2, True, .140625), (1, True, 0.), (1, False, 4/27)]:
    h = np.array([1e-5, 0., 0.])
    grad = (loss(z+h,k,renorm)-loss(z-h,k,renorm))/(2*h[0])
    print("k", k, "renorm", renorm, "weights", gate(z,k,renorm), "gradient", grad)
    assert np.isclose(grad, want)

# Eight top-1 assignments and four queues. No rerouting.
loads = np.bincount([0, 0, 0, 0, 0, 1, 2, 3], minlength=4)
for factor, want in [(1,3), (1.5,2), (2.5,0)]:
    capacity = int(np.ceil(factor*loads.sum()/len(loads)))
    excess = (loads-capacity).clip(min=0).sum()
    print("slots per expert", capacity, "overflow", excess)
    assert excess == want
