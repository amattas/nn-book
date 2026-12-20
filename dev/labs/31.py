# SPDX-License-Identifier: MIT
"""Lab 31. Independent guesses with a verifier that prefers rare persuasive errors."""
import numpy as np
rng = np.random.default_rng(42)
def curves(bad, good):
    n = np.arange(1,65)
    return 1-(1-good)**n, (1-bad)**n - (1-bad-good)**n

GOOD = .35
BAD = .02
coverage, selected = curves(BAD, GOOD)
best = selected.argmax()+1
print("best budget", best)
if BAD == .02 and GOOD == .35:
    assert best == 7
    assert np.all(np.diff(selected[:7]) > 0) and np.all(np.diff(selected[6:]) < 0)
    assert np.allclose(selected[5:8], [.823319, .828736, .825947], atol=1e-6)
print("tries  coverage  selected  simulation")
for n in [1, 4, 7, 8, 16, 32, 64]:
    counts = rng.multinomial(n, [1-BAD-GOOD, GOOD, BAD], size=50000)
    won = (counts[:,2]==0) & (counts[:,1]>0)
    print(f"{n:5}  {coverage[n-1]:8.5f}  {selected[n-1]:8.5f}  {won.mean():10.5f}")
    assert abs(won.mean()-selected[n-1]) < .01
clean_coverage, clean_selected = curves(0., GOOD)
assert np.allclose(clean_coverage, clean_selected)
print("best budget without persuasive errors", clean_selected.argmax()+1)
assert clean_selected.argmax()+1 == 64

# Repeating one draw makes all candidates succeed or fail together.
outcomes = rng.choice(3, size=50000, p=[1-BAD-GOOD, GOOD, BAD])
for n in (1, 7, 64):
    batch = np.broadcast_to(outcomes[:, None], (len(outcomes), n))
    covered = (batch == 1).any(axis=1)
    picked = covered & ~(batch == 2).any(axis=1)
    assert np.array_equal(covered, picked) and abs(picked.mean()-GOOD) < .01
    print(f"{n} identical attempts, success {picked.mean():.5f}")
theta = 0.
for _ in range(100):
    theta -= .1*((theta-1) + 3*theta)
assert np.isclose(theta, .25)
assert np.isclose(theta-1 + 3*theta, 0)
A = B = np.eye(1)
z, goal, rho = np.array([2.]), np.array([5.]), .5
u = np.linalg.solve(B.T@B + rho*np.eye(1), B.T@(goal-A@z))
print(f"retained parameter {theta:.4f}, action {u[0]:.4f}")
assert np.allclose(B.T @ (A@z+B@u-goal) + rho*u, 0)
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
