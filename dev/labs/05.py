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
