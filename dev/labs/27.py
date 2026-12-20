# SPDX-License-Identifier: MIT
"""Lab 27. Compare reward gradients, preference fitting and hill climbing."""
from math import exp, log
def sigmoid(z):
    return 1/(1+exp(-z))

def reward_gradient(z, baseline, rewards):
    p = sigmoid(z)
    return p*(rewards[0]-baseline)*(1-p)+(1-p)*(rewards[1]-baseline)*(-p)

assert abs(reward_gradient(log(3), .5, (1., 1.))) < 1e-12
for b in (-2., 0., .25, .75, 3.):
    g = reward_gradient(log(3), b, (1.,0.))
    variance = .75*((1-b)*.25-g)**2 + .25*(b*.75-g)**2
    print(f"baseline {b}, gradient {g:.4f}, variance {variance:.6f}")
    assert abs(variance - 3/16*(b-.25)**2) < 1e-12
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
    print(f"{method} true success probability {sigmoid(z):.6f}")
    assert round(sigmoid(z), 3) == {"exact": .938, "flawed": .062, "preference": .949}[method]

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
    print(f"two tokens {z} {w} gradients {dz:.6g} {dw:.6g}")

# Post-training by local search. Store the probability of A as a count
# of tickets out of four. The evaluator can inspect every ticket.
def climb(start, neighbors, score):
    path = [start]
    while True:
        current = path[-1]
        best = max([current, *neighbors(current)], key=score)
        if score(best) <= score(current):
            return path
        path.append(best)


def nearby(k):
    return [j for j in (k-1, k+1) if 0 <= j <= 4]


def comparison_share(k):
    return k / 4


def reversed_reward(k):
    return 1 - comparison_share(k)


for checker, target in [(comparison_share, [2, 3, 4]),
                        (reversed_reward, [2, 1, 0]),
                        (lambda k: 1, [2])]:
    path = climb(2, nearby, checker)
    assert path == target
    print("A tickets out of four", path, "checker", [checker(k) for k in path],
          "passes both tests", [comparison_share(k) for k in path])

# Select the better of two independent proposals. Fitting the winner
# distribution exactly is possible here because there are only two choices.
p = .5
for expected_share in (.75, .9375):
    pairs = [(a, b, pa*pb) for a, pa in [('A', p), ('B', 1-p)]
             for b, pb in [('A', p), ('B', 1-p)]]
    winner_share = sum(mass for a, b, mass in pairs if 'A' in (a, b))
    assert winner_share == 1 - (1-p)**2 == expected_share
    print("Before fitting", p, "after fitting pair winners", winner_share)
    # Fit the log odds so a new single draw has the winners' distribution.
    z_fit = log(winner_share / (1 - winner_share))
    assert abs(z_fit - log(3 if p == .5 else 15)) < 1e-12
    assert abs(sigmoid(z_fit) - winner_share) < 1e-12
    p = winner_share

# Each bit toggles one of two changes. A joint change can cross a valley.
tests_passed = {(0, 0): 3, (1, 0): 2, (0, 1): 2, (1, 1): 4}
def flip_one(bits):
    a, b = bits
    return [(1-a, b), (a, 1-b)]

assert climb((0, 0), flip_one, tests_passed.get) == [(0, 0)]
assert climb((0, 0), lambda bits: list(tests_passed), tests_passed.get) == [(0, 0), (1, 1)]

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
