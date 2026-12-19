"""Trace signal and gradient power through identically seeded ReLU stacks."""
import numpy as np


def trace(gain, residual=False, depth=20, width=64):
    rng = np.random.default_rng(123)
    # Rows are examples. W is output by input.
    x = rng.normal(size=(32, width))
    tape = []
    initial = np.mean(x**2)
    for _ in range(depth):
        w = rng.normal(size=(width, width)) * np.sqrt(gain / width)
        z = x @ w.T
        tape.append((w, z > 0))
        x = np.maximum(z, 0) + (x if residual else 0)
    g = rng.normal(size=x.shape)  # derivative of a fixed linear readout
    final = np.mean(g**2)
    for w, active in reversed(tape):
        g = (g * active) @ w + (g if residual else 0)
    return np.mean(x**2) / initial, np.mean(g**2) / final


if __name__ == "__main__":
    a = trace(1)
    b = trace(2)
    print("forward and backward power ratios")
    print("gain 1", *a)
    print("gain 2", *b)
    print("zero residual branch", *trace(0, True))
    assert np.allclose(np.array(a) * 2**20, b)
    assert trace(0, True) == (1., 1.)
