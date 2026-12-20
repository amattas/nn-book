# SPDX-License-Identifier: MIT
"""Lab 25. Fit the best linear denoiser on a Gaussian and integrate its flow."""
import numpy as np
rng = np.random.default_rng(21)
noise, data = rng.normal(size=(2, 50000))
data *= 2
x = 0.8*data + 0.6*noise
w = (x @ noise)/(x @ x)
print(f"fitted noise coefficient {w:.5f}, population {.6/2.92:.5f}")
assert abs(w-.6/2.92) < .003

# Path (1-t)*noise + t*data. The optimal velocity is a(t)*x.
def a(t):
    return (4*t-(1-t))/((1-t)**2+4*t**2)

def scale(n, midpoint=False, multiplier=1.):
    y = 1.
    for i in range(n):
        slope = y*a(i/n)*multiplier
        if midpoint:
            half = y + slope/(2*n)
            slope = half*a((i+.5)/n)*multiplier
        y += slope/n
    return y

errors = []
for n in (1, 4, 16, 64, 256):
    s = scale(n)
    print(f"{n} calls, Euler scale {s:.6f}")
    if n >= 4:
        mid = scale(n//2, midpoint=True)
        print(f"{n} calls, midpoint scale {mid:.6f}")
        assert abs(mid-2) < abs(s-2)
        if n == 4:
            assert round(s, 2) == 1.36 and round(mid, 3) == 1.978
        if n == 256:
            assert round(s, 3) == 1.988
    errors.append(abs(s-2))
assert scale(1)==0 and errors[-1]<.02 and np.all(np.diff(errors)<0)

# A deliberately biased field, not the fitted noise predictor.
for steps in (4, 16384):
    exact = scale(steps)
    biased = scale(steps, multiplier=1.01)
    print(f"{steps} Euler steps, exact field {exact:.5f}, 1% high {biased:.5f}")
    solver_error = abs(exact-2)
    field_effect = abs(biased-exact)
    if steps == 4:
        assert solver_error > field_effect
    else:
        assert solver_error < field_effect
        assert np.isclose(biased, 2**1.01, atol=.001)
        assert round(biased, 3) == 2.014 and round(exact, 3) == 2.0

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
