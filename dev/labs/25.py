# SPDX-License-Identifier: MIT
"""Lab 25. Fit a Gaussian denoiser, then integrate an exact flow velocity.

Try: Set DATA_SD to 3. How does the best noise coefficient change?
"""
import numpy as np

DATA_SD = 2.0
rng = np.random.default_rng(21)
noise, data = rng.normal(size=(2, 50000))
data *= DATA_SD
x = 0.8*data + 0.6*noise
w = (x @ noise)/(x @ x)
variance = .64*DATA_SD**2 + .36
population = .6 / variance
se = np.sqrt((1-.36/variance)/(x.size*variance))
print(f"fitted noise coefficient {w:.5f}, population {population:.5f}")
assert abs(w-population) < 4*se, f"{w=}, {population=}, {se=}"

# Path (1-t)*noise + t*data. The optimal velocity is a(t)*x.
def a(t):
    return (DATA_SD**2*t-(1-t))/((1-t)**2+DATA_SD**2*t**2)


for t in (.25, .5):
    xt = (1-t)*noise + t*data
    fitted = (xt @ (data-noise))/(xt @ xt)
    print(f"time {t}: fitted velocity slope {fitted:.4f}, exact {a(t):.4f}")
    if DATA_SD == 2.0:
        assert abs(fitted-a(t)) < .02, f"{t=}, {fitted=}"
if DATA_SD == 2.0:
    t = .2
    minimum = np.hypot(1-t, DATA_SD*t)
    assert np.isclose(a(t), 0) and round(minimum, 2) == .89, minimum
    print(f"time {t}: minimum scale {minimum:.5f}")
    assert np.isclose(a(.5), 1.2), f"{a(.5)=}"
    assert round(population, 5) == .20548, f"{population=}"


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
    print(f"{n} call{'s' if n != 1 else ''}, Euler scale {s:.6f}")
    if n >= 4:
        mid = scale(n//2, midpoint=True)
        print(f"{n} calls, midpoint scale {mid:.6f}")
        if DATA_SD == 2.0:
            assert abs(mid-DATA_SD) < abs(s-DATA_SD), f"{mid=}, {s=}"
        if DATA_SD == 2.0 and n == 4:
            assert round(s, 2) == 1.36, f"{s=}"
            assert round(mid, 3) == 1.978, f"{mid=}"
        if DATA_SD == 2.0 and n == 256:
            assert round(s, 3) == 1.988, f"{s=}"
    errors.append(abs(s-DATA_SD))
assert scale(1) == 0, f"{scale(1)=}"
if DATA_SD == 2.0:
    assert round(scale(16), 3) == 1.823, f"{scale(16)=}"
    assert errors[-1] < .02, f"{errors=}"
    assert np.all(np.diff(errors)<0), f"{errors=}"

# A deliberately biased field, not the fitted noise predictor.
for steps in (4, 16384):
    exact = scale(steps)
    biased = scale(steps, multiplier=1.01)
    print(f"{steps} Euler steps, exact field {exact:.5f}, 1% high {biased:.5f}")
    solver_error = abs(exact-DATA_SD)
    field_effect = abs(biased-exact)
    if DATA_SD != 2.0:
        continue
    if steps == 4:
        assert solver_error > field_effect, f"{solver_error=}, {field_effect=}"
    else:
        assert solver_error < field_effect, f"{solver_error=}, {field_effect=}"
        assert np.isclose(biased, 2 ** 1.01, atol=0.001), f"{biased=}"
        assert round(biased, 3) == 2.014, f"{biased=}"
        assert round(exact, 3) == 2.0, f"{exact=}"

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
