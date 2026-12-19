"""Fit the best linear denoiser on a Gaussian and integrate its flow."""
import numpy as np
rng = np.random.default_rng(21)
noise, data = rng.normal(size=(2, 50000))
data *= 2
x = 0.8*data + 0.6*noise
w = (x @ noise)/(x @ x)
print("fitted noise coefficient", w, "population", .6/2.92)
assert abs(w-.6/2.92) < .01

# Path (1-t)*noise + t*data. The optimal velocity is a(t)*x.
def a(t):
    return (4*t-(1-t))/((1-t)**2+4*t**2)

def scale(n):
    y = 1.
    for i in range(n):
        y += y*a(i/n)/n
    return y

errors = []
for n in (1, 4, 16, 64, 256):
    s = scale(n)
    print(n, "Euler steps, scale", s, "sample std", (s*noise).std())
    errors.append(abs(s-2))
assert scale(1)==0 and errors[-1]<.02 and np.all(np.diff(errors)<0)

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
