"""Two causal heads, explicit backward pass and a prefix-invariance test."""
import numpy as np

rng = np.random.default_rng(42)
n, d, heads = 5, 4, 2
k = d // heads
x = rng.normal(size=(n, d))
wq, wk, wv, wo = rng.normal(size=(4, d, d)) / np.sqrt(d)
target = rng.normal(size=(n, d))


def forward(x, wq, causal=True):
    y = np.empty_like(x)
    tape = []
    for i in range(heads):
        sl = slice(i*k, (i+1)*k)
        q, key, v = [x @ w[sl].T for w in (wq, wk, wv)]
        scores = q @ key.T / np.sqrt(k)
        if causal:
            scores[np.triu_indices(len(x), 1)] = -np.inf
        a = np.exp(scores - scores.max(axis=1, keepdims=True))
        a /= a.sum(axis=1, keepdims=True)
        y[:, sl] = a @ v
        tape.append((sl, key, v, a))
    out = x + y @ wo.T
    return out, tape


def loss(w):
    return .5 * np.sum((forward(x, w)[0] - target)**2)


out, tape = forward(x, wq)
dy = (out - target) @ wo
dw = np.zeros_like(wq)
for sl, key, v, a in tape:
    da = dy[:, sl] @ v.T
    ds = a * (da - (a*da).sum(axis=1, keepdims=True))
    dq = ds @ key / np.sqrt(k)
    dw[sl] = dq.T @ x
    assert np.allclose(ds.sum(axis=1), 0.)

num = np.zeros_like(dw)
for idx in np.ndindex(dw.shape):
    e = np.zeros_like(dw)
    e[idx] = 1e-5
    num[idx] = (loss(wq+e) - loss(wq-e)) / (2e-5)
print("max gradient error", np.max(np.abs(dw-num)))
assert np.allclose(dw, num, atol=1e-8, rtol=0)
assert loss(wq - .001*dw) < loss(wq)
changed = x.copy()
changed[-1] += 10
assert np.allclose(out[:-1], forward(changed, wq)[0][:-1])
delta = forward(x, wq, False)[0] - forward(changed, wq, False)[0]
print("largest earlier change without mask", np.abs(delta[:-1]).max())
assert np.abs(delta[:-1]).max() > .01
