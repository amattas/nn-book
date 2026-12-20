# SPDX-License-Identifier: MIT
"""Lab 29. Two temporal reads and a sparse answer head. All parameters are synthetic.

Try: Set OWN_SHARE to .5. Can the experts still tell which event came first?
"""
import numpy as np

OWN_SHARE = .75

def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def read_times(times, a):
    return softmax(np.eye(2)*np.log(a/(1-a))) @ np.array(times)


def answer(times, g=np.log(3.), a=.75):
    reads = read_times(times, a)
    d = 2*(reads[1]-reads[0])
    logits = np.array([g, 0., -2.])
    active = np.argsort(-logits)[:2]
    weights = softmax(logits[active])
    slopes = np.array([4., 2., -1.])
    z = weights @ (slopes[active]*d)
    return 1/(1+np.exp(-z))

rows = softmax(np.array([[1000., 999.], [1., 0.]]))
assert np.allclose(rows, [np.e / (1 + np.e), 1 / (1 + np.e)]), f"{rows=}"

x = [.2, .8]
print(f"own share {OWN_SHARE}, chance the click came first {answer(x, a=OWN_SHARE):.7f}")
for a in (.51, .75):
    reads = read_times(x, a)
    assert np.isclose(reads[1]-reads[0], (2*a-1)*.6), f"{a=}, {reads=}"
assert np.isclose(answer(x, a=0.5), 0.5), f"{x=}"
p = answer(x)
for times in [x, x[::-1], [0., 0.], [10.2, 10.8], [1.2, .8], [.8, .8]]:
    print(f"times {times}, chance the click came first {answer(times):.7f}")
tie = answer([0.8, 0.8])
early = answer([0.79, 0.8])
late = answer([0.81, 0.8])
offset = answer([1.2, 0.8])
assert np.isclose(tie, 0.5), f"{tie=}"
assert early > 0.5, f"{early=}"
assert late < 0.5, f"{late=}"
assert round(offset, 3) == 0.198, offset
assert np.isclose(offset, 1 / (1 + np.exp(1.4))), f"{offset=}"
assert np.allclose([answer(x[::-1]), answer([0.0, 0.0]), answer([10.2, 10.8])], [1 - p, 0.5, p]), f"{p=}, {x=}"
g, h = np.log(3.), 1e-5
fd = (-np.log(answer(x, g+h))+np.log(answer(x, g-h)))/(2*h)
alpha = 1/(1+np.exp(-g))
reads = read_times(x, .75)
d = 2*(reads[1]-reads[0])
grad = (p-1)*(4-2)*d*alpha*(1-alpha)
print(f"router derivative {fd:.6f} {grad:.6f}")
before, after = answer(x, -1.9), answer(x, -2.1)
skipped = (answer(x, -3+h)-answer(x, -3-h))/(2*h)
print(f"crossing the boundary {before:.6f} to {after:.6f}, skipped slope {skipped:.6f}")
assert round(before, 3) == 0.795, f"{before=}"
assert round(after, 3) == 0.728, f"{after=}"
assert skipped == 0, f"{skipped=}"
assert np.isclose(fd, grad), f"{fd=}, {grad=}"
assert np.isclose(p, 0.89090318), f"{p=}"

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
