"""Compare reward gradients and preference fitting on a two-action bandit."""
from math import exp, log
def sigmoid(z):
    return 1/(1+exp(-z))

def reward_gradient(z, baseline, rewards):
    p = sigmoid(z)
    return p*(rewards[0]-baseline)*(1-p)+(1-p)*(rewards[1]-baseline)*(-p)

for b in (-2.,0.,.75,3.):
    g = reward_gradient(log(3), b, (1.,0.))
    print("baseline", b, "gradient", g)
    assert abs(g-3/16) < 1e-12

# A is correct. The flawed checker prefers B. DPO uses a fixed A>B pair.
for method in ("exact", "flawed", "preference"):
    z = 0.
    for step in range(40):
        if method == "preference":
            beta, z_ref = 1.,0.
            grad = beta*sigmoid(-beta*(z-z_ref))
        else:
            rewards = (1.,0.) if method=="exact" else (0.,1.)
            grad = reward_gradient(z, .5, rewards)
        z += .5*grad
    print(method, "true success probability", sigmoid(z))
    assert (sigmoid(z)<.1 if method=="flawed" else sigmoid(z)>.9)

# Two-token extension. Only AB pays. B as first token leads to a fair coin.
def expected(z, w):
    p, q = sigmoid(z), sigmoid(w)
    paths = {"AA": p*(1-q), "AB": p*q, "BA": (1-p)/2, "BB": (1-p)/2}
    assert abs(sum(paths.values())-1) < 1e-12
    return paths["AB"]

for z, w in [(0., 0.), (-6., 0.)]:
    h = 1e-5
    dz = (expected(z+h,w)-expected(z-h,w))/(2*h)
    dw = (expected(z,w+h)-expected(z,w-h))/(2*h)
    p, q = sigmoid(z), sigmoid(w)
    assert abs(dz-p*(1-p)*q)<1e-9 and abs(dw-p*q*(1-q))<1e-9
    print("two tokens", z,w, "gradients", dz,dw)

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
