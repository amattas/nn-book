"""A one-cell LSTM holds a pulse with fixed, programmable gates."""
import numpy as np

def run(pulse, f, steps=100, close=False):
    c = .5 * np.tanh(pulse)
    h = .5 * np.tanh(c)
    for t in range(steps):
        c = f*c  # candidate is tanh(0), input gate still 0.5
        o = 1e-6 if close and t < steps-1 else .5
        h = o*np.tanh(c)
        if close and t == 49:
            assert abs(h) < 1e-6
    return h

a = np.arctanh(.8)
for f in (.90, .99, .999):
    slope = .5*(1-np.tanh(.4*f**100)**2)*f**100*.5*(1-.8**2)
    eps = 1e-5
    fd = (run(a+eps, f)-run(a-eps, f))/(2*eps)
    print('retention, cell ratio, output, slope', f, f**100, run(a, f), fd)
    assert np.isclose(slope, fd, atol=1e-10, rtol=1e-7)
    assert run(a, f, close=True) == run(a, f)
