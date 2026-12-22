# SPDX-License-Identifier: MIT
"""Lab 32. Independent guesses with a verifier that prefers rare persuasive errors.

Try: Set BAD to 0. Which budget wins when wrong answers always score lower?
"""
import numpy as np
rng = np.random.default_rng(42)
def curves(bad, good):
    n = np.arange(1,65)
    return 1-(1-good)**n, (1-bad)**n - (1-bad-good)**n

GOOD = .35
BAD = .02
P = [1-BAD-GOOD, GOOD, BAD]
coverage, selected = curves(BAD, GOOD)
best = selected.argmax()+1
print("best budget", best)
if BAD == .02 and GOOD == .35:
    assert best == 7, f"{best=}"
    assert np.all(np.diff(selected[:7]) > 0), f"{selected=}"
    assert np.all(np.diff(selected[6:]) < 0), f"{selected=}"
    assert np.allclose(selected[5:8], [0.823319, 0.828736, 0.825947], atol=1e-06), f"{selected=}"
    assert round(coverage[6], 3) == .951, f"{coverage[6]=}"
    assert round(selected[-1], 3) == .274, f"{selected[-1]=}"
    _, rarer = curves(.01, GOOD)
    assert rarer.argmax() + 1 == 9 and round(rarer.max(), 3) == .896 and round(rarer[-1], 3) == .526, f"{rarer=}"
    print(f"BAD 0.01: best budget {rarer.argmax() + 1}, peak {rarer.max():.3f}, {rarer[-1]:.3f} at 64")
print("tries  coverage  selected  simulation")
types = rng.choice(3, size=(50000, 64), p=P)
scores = np.array([0, 1, 2])[types]
for n in [1, 4, 7, 8, 16, 32, 64]:
    winner = types[np.arange(len(types)), scores[:, :n].argmax(axis=1)]
    sim = (winner == 1).mean()
    print(f"{n:5}  {coverage[n-1]:8.5f}  {selected[n-1]:8.5f}  {sim:10.5f}")
    assert abs(sim - selected[n - 1]) < 0.01, f"{sim=}, {n=}"
clean_coverage, clean_selected = curves(0., GOOD)
assert np.allclose(clean_coverage, clean_selected), f"{clean_selected=}"
print("best budget without persuasive errors", clean_selected.argmax()+1)
assert clean_selected.argmax() + 1 == 64, f"{clean_selected=}"

# Each later attempt copies the first with copy probability r, else draws fresh.
def copied(r, n):
    a = r + (1-r)*(1-BAD)
    b = r + (1-r)*(1-BAD-GOOD)
    return GOOD*a**(n-1) + (1-BAD-GOOD)*(a**(n-1)-b**(n-1))
first = rng.choice(3, size=50000, p=P)
fresh = rng.choice(3, size=(50000, 63), p=P)
for r in (0., .5, 1.):
    copy = rng.random((50000, 63)) < r
    batch = np.concatenate([first[:, None], np.where(copy, first[:, None], fresh)], axis=1)
    for n in (1, 7, 64):
        b = batch[:, :n]
        ok = ((b == 1).any(axis=1) & ~(b == 2).any(axis=1)).mean()
        unit = "attempt" if n == 1 else "attempts"
        print(f"copy probability {r:.1f}, {n:2} {unit}, selected accuracy {ok:.5f}, exact {copied(r, n):.5f}")
        assert abs(ok - copied(r, n)) < 0.01, f"{ok=}, {n=}"
assert np.allclose([copied(0.0, n) for n in range(1, 65)], selected), f"{selected=}"
if BAD == .02 and GOOD == .35:
    # After an initial miss, each later try misses if it copies or draws another miss.
    half_coverage = 1 - (1-GOOD) * (.5 + .5*(1-GOOD))**6
    print(f"half-copy coverage at seven attempts {half_coverage:.5f}")
    assert round(half_coverage, 3) == .795, half_coverage
    partial = [copied(0.5, 7), copied(0.5, 64)]
    assert half_coverage < coverage[6] and partial[0] < selected[6] and partial[1] > selected[-1]
    assert np.allclose([copied(1., n) for n in (1, 7, 64)], GOOD)
    assert np.allclose(partial, [0.73803, 0.52029], atol=1e-05), f"{partial=}"

theta = 0.
for _ in range(100):
    theta -= .1*((theta-1) + 3*theta)
assert np.isclose(theta, 0.25), f"{theta=}"
assert np.isclose(theta - 1 + 3 * theta, 0), f"{theta=}"
A = B = np.eye(1)
h, goal, rho = np.array([2.]), np.array([5.]), .5
u = np.linalg.solve(B.T@B + rho*np.eye(1), B.T@(goal-A@h))
print(f"retained parameter {theta:.4f}, action {u[0]:.4f}")
assert np.allclose(B.T @ (A @ h + B @ u - goal) + rho * u, 0), f"{rho=}, {u=}"
assert np.isclose(u[0], 2.0), f"{u=}"

# MIT License
#
# Copyright (c) 2026 Anthony Mattas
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
