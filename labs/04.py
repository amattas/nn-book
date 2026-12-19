"""Deterministic recall and an exact two-spin likelihood derivative."""
from itertools import product
import numpy as np

def recall(W, cue):
    s = cue.copy()
    energy = lambda: -0.5 * s @ W @ s
    trace = [energy()]
    for _ in range(100):
        previous = s.copy()
        for i in range(len(s)):
            f = W[i] @ s
            if f != 0 and np.sign(f) != s[i]:
                s[i] *= -1
                trace.append(energy())
                assert trace[-1] < trace[-2]
        if np.array_equal(previous, s):
            return s, trace
    raise RuntimeError('No convergence')

def log_prob(w):
    p = np.array([a*b for a,b in product((-1,1), repeat=2)])
    return w-np.log(np.exp(w*p).sum())  # log P(+,+)

if __name__ == '__main__':
    memory = np.array([1,-1,1,-1])
    W = np.outer(memory,memory)/len(memory)
    np.fill_diagonal(W,0)
    for i in range(4):
        cue = memory.copy()
        cue[i] *= -1
        result, trace = recall(W,cue)
        print(cue, '->', result, trace)
        assert np.array_equal(result, memory)
        assert np.allclose(trace,[0,-1.5])
    W2 = np.array([[0,1],[1,0]])
    start = np.array([1,-1])
    step = np.sign(W2 @ start)
    assert np.array_equal(step,-start)
    assert np.array_equal(np.sign(W2 @ step),start)
    print('sequential',recall(W2,start))
    eps = 1e-5
    w = np.log(3)/2
    numerical = (log_prob(w+eps)-log_prob(w-eps))/(2*eps)
    print('P(+,+)',np.exp(log_prob(w)), 'log gradient',numerical)
    assert np.isclose(np.exp(log_prob(w)),3/8)
    assert np.isclose(numerical,1-np.tanh(w))
    assert np.isclose(numerical,0.5)
