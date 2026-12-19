"""Two fixed-context probes trained on a balanced disambiguation task."""
import numpy as np

# ('the', hidden word, right clue), class 0 = bat, 1 = bank
samples = [('the', 'bat', 'flew'), ('the', 'bank', 'lent')] * 16
y = np.array([int(word == 'bank') for left, word, right in samples])
t = np.eye(2)[y]
left = np.ones((len(y), 1))
right = np.array([[1 if clue == 'lent' else -1]
                  for _, _, clue in samples])
for name, x in [('prefix', left), ('masked', np.hstack([left, right]))]:
    w = np.zeros((2, x.shape[1]))
    for step in range(201):
        logits = x @ w.T
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        loss = -np.log(p[np.arange(len(y)), y]).mean()
        if step < 200:
            w -= .5 * (p-t).T @ x / len(y)
    print(name, loss, "nats", np.exp(loss), "effective alternatives")
    if name == "prefix":
        assert np.isclose(loss, np.log(2))
    else:
        assert loss < .01

# Illustrative equal-exponent compute allocation.
budget = 6e18
opt_n = np.sqrt(budget/6)
opt_d = budget/(6*opt_n)
print("illustrative optimal parameters and tokens", opt_n, opt_d)
assert np.isclose(opt_n, 1e9) and np.isclose(opt_d, 1e9)
