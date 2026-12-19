"""Independent guesses with a verifier that prefers rare persuasive errors."""
import numpy as np
rng = np.random.default_rng(42)
def curves(bad=.02, good=.35):
    n = np.arange(1,65)
    return 1-(1-good)**n, (1-bad)**n - (1-bad-good)**n

coverage, selected = curves()
assert np.argmax(selected)+1 == 7
for n in [1, 4, 7, 8, 16, 32, 64]:
    counts = rng.multinomial(n, [.63,.35,.02], size=50000)
    won = (counts[:,2]==0) & (counts[:,1]>0)
    print(n, "coverage, selected, simulation", coverage[n-1], selected[n-1], won.mean())
    assert abs(won.mean()-selected[n-1]) < .01
assert np.allclose(curves(0)[0], curves(0)[1])
theta = 1/(1+3)
assert np.isclose(theta-1 + 3*theta, 0)
A = B = np.eye(1)
z, goal, rho = np.array([2.]), np.array([5.]), .5
u = np.linalg.solve(B.T@B + rho*np.eye(1), B.T@(goal-A@z))
print("retained parameter and action", theta, u)
assert np.isclose(u[0], 2.)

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
