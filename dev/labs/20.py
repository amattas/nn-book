# SPDX-License-Identifier: MIT
"""Lab 20. Two causal heads, explicit backward pass and a prefix-invariance test.

Try changing changed[-1] to perturb the future token. Compare row and column normalization.
"""

import numpy as np

rng = np.random.default_rng(42)
n, d, heads = 5, 4, 2
k = d // heads
x = rng.normal(size=(n, d))
wq, wk, wv, wo = rng.normal(size=(4, d, d)) / np.sqrt(d)
target = rng.normal(size=(n, d))


def forward(x, wq, wk=wk, wv=wv, *, causal=True, axis=1):
    y = np.empty_like(x)
    tape = []
    for i in range(heads):
        sl = slice(i * k, (i + 1) * k)
        q, key, v = [x @ w[sl].T for w in (wq, wk, wv)]
        scores = q @ key.T / np.sqrt(k)
        if causal:
            scores[np.triu_indices(len(x), 1)] = -np.inf
        a = np.exp(scores - scores.max(axis=axis, keepdims=True))
        a /= a.sum(axis=axis, keepdims=True)
        y[:, sl] = a @ v
        tape.append((sl, q, key, v, a))
    out = x + y @ wo.T
    return out, tape


def loss(wq, wk, wv):
    return 0.5 * np.sum((forward(x, wq, wk, wv)[0] - target) ** 2)


def check_projection(index, analytic):
    weights = [wq.copy(), wk.copy(), wv.copy()]
    numeric = np.zeros_like(analytic)
    for idx in np.ndindex(analytic.shape):
        delta = np.zeros_like(analytic)
        delta[idx] = 1e-5
        weights[index] += delta
        upper = loss(*weights)
        weights[index] -= 2 * delta
        lower = loss(*weights)
        weights[index] += delta
        numeric[idx] = (upper - lower) / 2e-5
    assert np.allclose(analytic, numeric, atol=1e-8, rtol=0)


if __name__ == "__main__":
    out, tape = forward(x, wq)
    dy = (out - target) @ wo
    dwq, dwk, dwv = np.zeros((3, d, d))
    for sl, q, key, v, a in tape:
        # da and ds have shape (n,n). Each head sends back three (n,k) arrays.
        da = dy[:, sl] @ v.T
        ds = a * (da - (a * da).sum(axis=1, keepdims=True))
        dq = ds @ key / np.sqrt(k)
        dk = ds.T @ q / np.sqrt(k)
        dv = a.T @ dy[:, sl]
        dwq[sl] = dq.T @ x
        dwk[sl] = dk.T @ x
        dwv[sl] = dv.T @ x
        assert np.allclose(ds.sum(axis=1), 0.0)
    for index, gradient in enumerate((dwq, dwk, dwv)):
        check_projection(index, gradient)
    print("query, key and value gradient errors at most 1e-8")
    assert loss(wq - 0.001 * dwq, wk, wv) < loss(wq, wk, wv)
    changed = x.copy()
    changed[-1] += 10
    assert np.allclose(out[:-1], forward(changed, wq)[0][:-1])
    delta = forward(x, wq, causal=False)[0] - forward(changed, wq, causal=False)[0]
    print(
        "largest earlier change without mask", round(float(np.abs(delta[:-1]).max()), 6)
    )
    assert np.isclose(np.abs(delta[:-1]).max(), 2.45, atol=0.005)
    # A column denominator lets future queries affect earlier rows.
    leak = forward(x, wq, axis=0)[0] - forward(changed, wq, axis=0)[0]
    print(
        "largest earlier change with column normalization",
        round(float(np.abs(leak[:-1]).max()), 6),
    )
    assert np.isclose(np.abs(leak[:-1]).max(), 0.10, atol=0.005)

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
