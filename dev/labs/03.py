"""Compare a perceptron, a feature map, and a continuous delta update."""
import numpy as np

def train(X, y, epochs=25):
    # Append a constant feature so the last weight is the bias.
    X = np.column_stack((X, np.ones(len(X))))
    theta = np.zeros(X.shape[1])
    for epoch in range(1, epochs+1):
        updates = 0
        for x, t in zip(X, y):
            if t * (theta @ x) <= 0:
                theta += t * x
                updates += 1
        if updates == 0:
            return theta, epoch
    return theta, None

if __name__ == '__main__':
    X = np.array([[0,0],[0,1],[1,0],[1,1]])
    lifted = np.column_stack((X, X[:,0]*X[:,1]))
    both = np.array([-1,-1,-1,1])
    xor = np.array([-1,1,1,-1])
    for name, features, y, possible in [
        ('AND', X, both, True), ('XOR', X, xor, False),
        ('XOR plus product', lifted, xor, True)]:
        theta, epoch = train(features, y)
        print(name, theta, 'first clean pass', epoch)
        assert (epoch is not None) == possible
        if possible:
            assert np.all(y * (features @ theta[:-1]+theta[-1]) > 0)

    x = np.array([2.,1.,1.])
    theta = np.array([0.1,0.,0.])
    def loss(t):
        return 0.5 * (t @ x - 1.)**2
    grad = (theta @ x - 1.)*x
    eps = 1e-5
    numeric = [(loss(theta+eps*d)-loss(theta-eps*d))/(2*eps)
               for d in np.eye(len(x))]
    assert np.allclose(numeric, grad)
    for eta in [0.1, 0.4]:
        updated = theta - eta*grad
        print(eta, updated, loss(updated))
    assert np.isclose(loss(theta-0.1*grad), 0.0512)
    assert loss(theta-0.4*grad) > loss(theta)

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
