"""Two temporal reads and a sparse answer head. All parameters are synthetic."""
import numpy as np

def softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum(axis=-1, keepdims=True)

def answer(times, g=np.log(3.)):
    reads = softmax(np.eye(2)*np.log(3.)) @ np.array(times)
    d = 2*(reads[1]-reads[0])
    logits = np.array([g, 0., -2.])
    active = np.argsort(-logits)[:2]
    weights = softmax(logits[active])
    slopes = np.array([4., 2., -1.])
    z = weights @ (slopes[active]*d)
    return 1/(1+np.exp(-z))

x = [.2, .8]
p = answer(x)
for times in [x, x[::-1], [0., 0.], [10.2, 10.8], [.8, .8]]:
    print(times, answer(times))
assert np.allclose([answer(x[::-1]), answer([0., 0.]), answer([10.2, 10.8])], [1-p, .5, p])
g, h = np.log(3.), 1e-5
fd = (-np.log(answer(x, g+h))+np.log(answer(x, g-h)))/(2*h)
grad = (p-1)*1.2*.75*.25
print("router derivative", fd, grad)
assert np.isclose(fd, grad) and np.isclose(p, .89090318)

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
