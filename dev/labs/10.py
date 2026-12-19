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
