# SPDX-License-Identifier: MIT
"""Lab 25. Sparse gate gradients and capacity.

Try: Set LARGE_STEP to .0005. Does the second score still cross the boundary?
"""
import numpy as np

LARGE_STEP = .002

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

def difference(scores, coordinate, step, k=2, renorm=True):
    delta = np.zeros_like(scores)
    delta[coordinate] = step
    return (loss(scores+delta,k,renorm)-loss(scores-delta,k,renorm))/(2*step)

z = np.log([3., 1., 0.5])
for k, renorm, want, expected in [
    (2, True, .140625, [.75, .25, 0]),
    (1, True, 0., [1., 0, 0]),
    (1, False, 4/27, [2/3, 0, 0]),
]:
    weights = gate(z, k, renorm)
    assert np.allclose(weights, expected), f"{weights=}"
    grad = difference(z, 0, 1e-5, k, renorm)
    rule = "renormalized" if renorm else "original share"
    print(f"top-{k} {rule}, weights {weights.round(5)}, dL/dz[0] {grad:.6f}")
    assert np.isclose(grad, want), f"{grad=}, {want=}"

near = z.copy()
near[2] = -.001
small = difference(near, 1, .0001)
large = difference(near, 1, LARGE_STEP)
print(f"second score, small and large steps: {small:.6f}, {large:.6f}")
assert np.isclose(small, -.140625), f"{small=}"
if LARGE_STEP == .002:
    assert large < -100, f"{large=}"


def check_queues(tokens, k, loads, cases):
    experts = len(loads)
    assert loads.sum() == tokens*k, f"{loads=}"
    for factor, want in cases:
        capacity = int(np.ceil(factor*tokens*k/experts))
        excess = (loads-capacity).clip(min=0).sum()
        print(f"top-{k}, factor {factor}, slots per expert {capacity}, overflow {excess}")
        assert excess == want, f"{excess=}, {want=}"


loads = np.bincount([0, 0, 0, 0, 0, 1, 2, 3], minlength=4)
check_queues(8, 1, loads, [(1, 3), (1.25, 2), (1.5, 2), (2.5, 0)])
check_queues(4, 2, np.array([4, 2, 1, 1]), [(1, 2), (1.25, 1)])
