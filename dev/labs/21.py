# SPDX-License-Identifier: MIT
"""Lab 21. Two causal heads, explicit backward pass and a prefix-invariance test.

Try: Change PERTURBATION, the amount added to each entry of the last token.
Do earlier outputs stay fixed with row normalization? What changes with columns?
"""

import numpy as np

rng = np.random.default_rng(42)
n, d, heads = 5, 4, 2
k = d // heads
x = rng.normal(size=(n, d))
wq, wk, wv, wo = rng.normal(size=(4, d, d)) / np.sqrt(d)
target = rng.normal(size=(n, d))
PERTURBATION = 10


def forward(x, wq, wk=wk, wv=wv, wo=wo, *, causal=True, axis=1):
    y = np.empty_like(x)
    tape = []
    for head in range(heads):
        sl = slice(head * k, (head + 1) * k)
        q, key, v = [x @ w[sl].T for w in (wq, wk, wv)]
        scores = q @ key.T / np.sqrt(k)
        if causal:
            # Block j > i so position i cannot see later positions.
            scores[np.triu_indices(len(x), 1)] = -np.inf
        a = np.exp(scores - scores.max(axis=axis, keepdims=True))
        a /= a.sum(axis=axis, keepdims=True)
        y[:, sl] = a @ v
        tape.append((sl, q, key, v, a))
    out = x + y @ wo.T
    return out, tape, y


def loss(wq, wk, wv, wo=wo, x=x, *, causal=True):
    return 0.5 * np.sum((forward(x, wq, wk, wv, wo, causal=causal)[0] - target) ** 2)


def check_projection(index, analytic, *, causal):
    weights = [wq.copy(), wk.copy(), wv.copy(), wo.copy(), x.copy()]
    numeric = np.zeros_like(analytic)
    for idx in np.ndindex(analytic.shape):
        delta = np.zeros_like(analytic)
        delta[idx] = 1e-5
        weights[index] += delta
        upper = loss(*weights, causal=causal)
        weights[index] -= 2 * delta
        lower = loss(*weights, causal=causal)
        weights[index] += delta
        numeric[idx] = (upper - lower) / 2e-5
    assert np.allclose(analytic, numeric, atol=1e-8, rtol=0), np.max(
        np.abs(analytic - numeric)
    )


def checked_pass(causal):
    out, tape, y = forward(x, wq, causal=causal)
    dx = out - target  # The residual gives the input a direct gradient.
    dwo = (out - target).T @ y
    dy = (out - target) @ wo
    dwq, dwk, dwv = np.zeros((3, d, d))
    for sl, q, key, v, a in tape:
        if causal:
            assert np.all(np.triu(a, 1) == 0), a
            assert np.allclose(a.sum(axis=1), 1), a.sum(axis=1)
        # da and ds have shape (n,n). Each head sends back three (n,k) arrays.
        da = dy[:, sl] @ v.T
        ds = a * (da - (a * da).sum(axis=1, keepdims=True))
        dq = ds @ key / np.sqrt(k)
        dk = ds.T @ q / np.sqrt(k)
        dv = a.T @ dy[:, sl]
        dwq[sl] = dq.T @ x
        dwk[sl] = dk.T @ x
        dwv[sl] = dv.T @ x
        dx += dq @ wq[sl] + dk @ wk[sl] + dv @ wv[sl]
        assert np.allclose(ds.sum(axis=1), 0.0), ds.sum(axis=1)
    for index, gradient in enumerate((dwq, dwk, dwv, dwo, dx)):
        check_projection(index, gradient, causal=causal)
    return out, dwq, dwk, dwv


def two_key_lookup():
    """The chapter's hand-worked row: books (plural, 1) and window (singular, 0)."""
    q = np.array([np.sqrt(2), 0.0])
    keys = np.array([[np.log(3), 0.0], [0.0, 1.0]])
    values = np.array([1.0, 0.0])
    z = keys @ q / np.sqrt(2)
    a = np.exp(z - z.max())
    a /= a.sum()
    y_hat = a @ values
    assert np.allclose(a, [0.75, 0.25]) and np.isclose(y_hat, 0.75), (a, y_hat)
    # Squared loss against the target 1 ("certain plural").
    dy = y_hat - 1.0
    da = dy * values
    delta = a * (da - a @ da)  # Gradient with respect to the scores z.
    dvalues = dy * a
    assert np.allclose(delta, [-0.046875, 0.046875]), delta
    assert np.allclose(dvalues, [-0.1875, -0.0625]), dvalues
    # Masking window and renormalizing returns 1; zeroing its share without
    # renormalizing leaves 0.75.
    masked = np.exp(z[:1] - z[:1].max())
    assert np.isclose((masked / masked.sum()) @ values[:1], 1.0)
    assert np.isclose(a[0] * values[0], 0.75)
    print("two-key lookup: weights", a.round(4), "output", round(float(y_hat), 4))
    print("score gradients", delta.round(6), "value gradients", dvalues.round(4))


if __name__ == "__main__":
    two_key_lookup()
    out, dwq, dwk, dwv = checked_pass(causal=True)
    print("projection and input gradient errors at most 1e-8")
    after = loss(wq - 0.001 * dwq, wk - 0.001 * dwk, wv - 0.001 * dwv)
    assert after < loss(wq, wk, wv), after
    changed = x.copy()
    changed[-1] += PERTURBATION
    changed_prefix = forward(changed, wq)[0][:-1]
    assert np.allclose(
        out[:-1], changed_prefix
    ), f"Prefix change: {changed_prefix - out[:-1]}"
    unmasked = checked_pass(causal=False)[0]
    delta = unmasked - forward(changed, wq, causal=False)[0]
    if PERTURBATION:
        assert not np.allclose(delta[:-1], 0), f"{delta[:-1]=}"
        print("unmasked model: gradients correct, prefix leaks")
    print(
        "largest earlier change without mask", round(float(np.abs(delta[:-1]).max()), 6)
    )
    if PERTURBATION == 10:
        assert np.isclose(
            np.abs(delta[:-1]).max(), 2.45, atol=0.005
        ), f"{np.abs(delta[:-1]).max()=}"
    # A column denominator lets future queries affect earlier rows.
    column_out, tape, _ = forward(x, wq, axis=0)
    for _, _, _, _, a in tape:
        assert np.all(np.triu(a, 1) == 0), a
        assert np.allclose(a.sum(axis=0), 1), a.sum(axis=0)
        assert not np.allclose(a.sum(axis=1), 1), a.sum(axis=1)
    leak = column_out - forward(changed, wq, axis=0)[0]
    print(
        "largest earlier change with column normalization",
        round(float(np.abs(leak[:-1]).max()), 6),
    )
    if PERTURBATION == 10:
        assert np.isclose(
            np.abs(leak[:-1]).max(), 0.10, atol=0.005
        ), f"{np.abs(leak[:-1]).max()=}"

# MIT License
#
# Copyright (c) 2026 Anthony Mattas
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
