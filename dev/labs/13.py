# SPDX-License-Identifier: MIT
"""Lab 13. Trace signal and gradient power through identically seeded ReLU stacks.

Try: Set GAIN to 0.1. How much do the smaller corrections still amplify the signal?
"""

import numpy as np

GAIN = 1

def trace(gain, residual=False, depth=20, width=64, seed=123, return_masks=False):
    rng = np.random.default_rng(seed)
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
    ratios = np.mean(x**2) / initial, np.mean(g**2) / final
    if return_masks:
        return ratios, [mask for _, mask in tape]
    return ratios

if __name__ == "__main__":
    a, masks1 = trace(1, return_masks=True)
    b, masks2 = trace(2, return_masks=True)
    for layer, (x, y) in enumerate(zip(masks1, masks2), start=1):
        assert np.array_equal(x, y), f"Layer {layer}: {np.count_nonzero(x != y)} mask changes"
    print("forward and backward power ratios")
    print("gain 1", *(f"{value:.6g}" for value in a))
    print("gain 2", *(f"{value:.6g}" for value in b))
    zero_branch = trace(0, True)
    print("zero residual branch", *zero_branch)
    assert np.allclose(np.array(a) * 2**20, b), (a, b)
    assert zero_branch == (1.0, 1.0), f"{zero_branch=}"
    assert np.allclose(a, [1.287e-6, 5.731e-7], rtol=0.001, atol=0), a
    assert np.allclose(b, [1.3494, 0.6009], rtol=0.001), b
    residual = trace(GAIN, True)
    print(f"residual gain {GAIN}", *(f"{value:.6g}" for value in residual))
    if GAIN == 1:
        assert residual[0] > 1e6, residual
        assert 1.9 < residual[0] ** (1 / 20) < 2.3, residual
        assert 1.7 < residual[1] ** (1 / 20) < 1.9, residual
    gain4 = trace(4)
    assert np.allclose(gain4, np.array(b) * 2**20), f"{gain4=}, gain 2: {b}"
    runs = np.array([trace(2, seed=i) for i in range(20)])
    print("gain 2 range", runs.min(0).round(2), runs.max(0).round(2))
    assert np.allclose(runs.min(0), [0.11, 0.25], atol=0.005), runs.min(0)
    assert np.allclose(runs.max(0), [1.87, 1.50], atol=0.005), runs.max(0)

# MIT License
#
# Copyright (c) 2026 Anthony Mattas and contributors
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
