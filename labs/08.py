"""Train an Elman-style RNN by full BPTT on a one-bit delay."""
from itertools import product
import numpy as np

# Each row is a sequence. Each column is one time step.
X = np.array(list(product((-1., 1.), repeat=6)))
Y = (X[:, :-1] + 1) / 2
rng = np.random.default_rng(7)
U = rng.normal(0, .35, (4, 1))
W = rng.normal(0, .35, (4, 4))
v = rng.normal(0, .35, 4)


def evaluate(reset=False):
    states = [np.zeros((len(X), len(v)))]
    for x in X.T:
        past = states[0] if reset else states[-1]
        states.append(np.tanh(x[:, None] @ U.T + past @ W.T))
    logits = np.stack(states[2:], axis=1) @ v
    p = 1 / (1 + np.exp(-logits))
    loss = np.mean(np.logaddexp(0, logits) - Y * logits)
    if reset:
        return loss, p, None
    # No supervision at t=1. Later losses can still train the first step.
    ds = np.zeros_like(X)
    ds[:, 1:] = (p - Y) / Y.size
    dU, dW, dv = np.zeros_like(U), np.zeros_like(W), np.zeros_like(v)
    da = np.zeros_like(states[0])
    for t in range(X.shape[1], 0, -1):
        dv += states[t].T @ ds[:, t-1]
        dh = np.outer(ds[:, t-1], v) + da @ W
        da = dh * (1 - states[t]**2)
        dW += da.T @ states[t-1]
        dU += da.T @ X[:, [t-1]]
    return loss, p, (dU, dW, dv)


if __name__ == "__main__":
    for step in range(300):
        loss, p, grads = evaluate()
        for param, grad in zip((U, W, v), grads):
            param -= .35 * grad
    for reset in (False, True):
        loss, p, _ = evaluate(reset)
        acc = np.mean((p >= .5) == Y)
        print("Reset each step", reset, "loss", loss, "accuracy", acc)
        assert acc == (.5 if reset else 1.)
