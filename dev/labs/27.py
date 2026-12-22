# SPDX-License-Identifier: MIT
"""Lab 27. Learn action values, then steady a policy gradient with a baseline.

Try: Set GAMMA to 0.5. How much is the first move toward the ball worth now?
"""
from math import exp, log

import numpy as np

GAMMA = 0.9


def sigmoid(z):
    return 1 / (1 + exp(-z))


# Worked updates from Section 27.1: one temporal-difference step and one
# deep Q-network target, before and after the game ends.
v_new = 3 + 0.5 * (1 + 0.9 * 4 - 3)
assert abs(v_new - 3.8) < 1e-12, f"{v_new=}"
for done, target in ((0, 4.6), (1, 1.0)):
    y = 1 + 0.9 * (1 - done) * 4
    assert abs(y - target) < 1e-12, f"{y=}, {done=}"
    print(f"done {done}: target {y:.1f}, derivative of the loss {3 - y:+.1f}")
print(f"temporal-difference step moves 3 to {v_new:.1f}")

# A game of catch. The ball lands after three moves and the paddle starts
# three cells away, so it must move toward the ball every time. The state is
# (move number, distance). The point arrives only after the third move.
TOWARD, STAY = 0, 1


def play(state, action):
    step, distance = state
    distance -= action == TOWARD
    if step == 3:
        return None, float(distance == 0)
    return (step + 1, distance), 0.0


q = {(t, d): np.zeros(2) for t in (1, 2, 3) for d in range(4)}
rng = np.random.default_rng(27)
for episode in range(300):
    state = (1, 3)
    while state is not None:
        if rng.random() < 0.3:  # epsilon-greedy exploration
            action = int(rng.integers(2))
        else:
            action = int(np.argmax(q[state]))
        nxt, reward = play(state, action)
        target = reward if nxt is None else reward + GAMMA * q[nxt].max()
        q[state][action] += 0.5 * (target - q[state][action])
        state = nxt
for state in ((1, 3), (2, 2), (3, 1)):
    print(
        f"move {state[0]}, distance {state[1]}: "
        f"toward {q[state][TOWARD]:.3f}, stay {q[state][STAY]:.3f}"
    )
if GAMMA == 0.9:
    for state, value in (((1, 3), 0.81), ((2, 2), 0.9), ((3, 1), 1.0)):
        assert abs(q[state][TOWARD] - value) < 1e-6, f"{state=}, {q[state]=}"
        assert abs(q[state][STAY]) < 1e-12, f"{state=}, {q[state]=}"


# REINFORCE for one choice between A (reward 1) and B (reward 0).
def reward_gradient(z, baseline, rewards):
    p = sigmoid(z)
    return p * (rewards[0] - baseline) * (1 - p) + (1 - p) * (rewards[1] - baseline) * (
        -p
    )


tie = reward_gradient(log(3), 0.5, (1.0, 1.0))
assert abs(tie) < 1e-12, f"{tie=}"
for b in (-2.0, 0.0, 0.25, 0.75, 3.0):
    g = reward_gradient(log(3), b, (1.0, 0.0))
    variance = 0.75 * ((1 - b) * 0.25 - g) ** 2 + 0.25 * (b * 0.75 - g) ** 2
    print(f"baseline {b}, gradient {g:.4f}, variance {variance:.6f}")
    assert abs(variance - 3 / 16 * (b - 0.25) ** 2) < 1e-12, f"{variance=}, {b=}"
    assert abs(g - 3 / 16) < 1e-12, f"{g=}"

# Sample REINFORCE with a fixed seed. Each draw gives (R - b) times the log
# derivative: 1 - p = 0.25 for A, -p = -0.75 for B.
rng = np.random.default_rng(27)
drew_a = rng.random(20000) < 0.75
for b in (0.0, 0.25, 0.75):
    estimates = np.where(drew_a, (1 - b) * 0.25, (0 - b) * (-0.75))
    mean, var = estimates.mean(), estimates.var()
    print(f"sampled baseline {b}, mean {mean:.4f}, variance {var:.4f}")
    assert abs(mean - 3 / 16) < 0.005, f"{mean=}, {b=}"
    assert abs(var - 3 / 16 * (b - 0.25) ** 2) < 0.002, f"{var=}, {b=}"

# Sampled training: 2,000 seeded runs of 40 REINFORCE steps from even odds.
# The baseline leaves the average path alone but changes the spread.
spread = {}
for b in (0.25, 0.75):
    rng = np.random.default_rng(27)
    zs = np.zeros(2000)
    for step in range(40):
        ps = 1 / (1 + np.exp(-zs))
        drew = rng.random(2000) < ps
        zs += 0.5 * (drew - b) * np.where(drew, 1 - ps, -ps)
    final = 1 / (1 + np.exp(-zs))
    spread[b] = final.std()
    print(
        f"sampled runs, baseline {b}: mean success {final.mean():.3f}, spread {final.std():.3f}"
    )
    assert abs(final.mean() - 0.938) < 0.01, f"{final.mean()=}, {b=}"
assert spread[0.75] > 3 * spread[0.25], f"{spread=}"
assert (
    abs(spread[0.25] - 0.005) < 0.001 and abs(spread[0.75] - 0.021) < 0.001
), f"{spread=}"


# Three tokens. C first means "compare the numbers", S means skip it;
# L after C means "return the larger", F "return the first". After S the
# program returns input 1 or input 2 at random (S1, S2) and fails one order.
# A name token, big with chance u or m, never affects the reward. The opening
# writes it between C and the return; its position does not change the gradients.
# Only CL pays.
def path_probs(z, w):
    p, q = sigmoid(z), sigmoid(w)
    return {"CF": p * (1 - q), "CL": p * q, "S1": (1 - p) / 2, "S2": (1 - p) / 2}


def score_function(z, w, v):
    """Sequence REINFORCE: sum over paths and names of P(path) R(path) times
    the sum of per-token log derivatives with respect to z, w and v."""
    p, q, u = sigmoid(z), sigmoid(w), sigmoid(v)
    dlog = {"CF": (1 - p, -q), "CL": (1 - p, 1 - q), "S1": (-p, 0.0), "S2": (-p, 0.0)}
    probs = path_probs(z, w)
    reward = {"CF": 0.0, "CL": 1.0, "S1": 0.0, "S2": 0.0}
    grads = [0.0, 0.0, 0.0]
    for name, chance, dname in (("big", u, 1 - u), ("m", 1 - u, -u)):
        for k in probs:
            weight = probs[k] * chance * reward[k]
            grads[0] += weight * dlog[k][0]
            grads[1] += weight * dlog[k][1]
            grads[2] += weight * dname
    return grads


def expected(z, w):
    paths = path_probs(z, w)
    assert abs(sum(paths.values()) - 1) < 1e-12, f"{paths=}"
    return paths["CL"]


for z, w in [(0.0, 0.0), (-6.0, 0.0)]:
    h = 1e-5
    dz = (expected(z + h, w) - expected(z - h, w)) / (2 * h)
    dw = (expected(z, w + h) - expected(z, w - h)) / (2 * h)
    p, q = sigmoid(z), sigmoid(w)
    assert abs(dz - p * (1 - p) * q) < 1e-09, f"{dz=}, {q=}"
    assert abs(dw - p * q * (1 - q)) < 1e-09, f"{dw=}, {p=}"
    sz, sw, sv = score_function(z, w, 1.0)
    assert abs(sz - dz) < 1e-9 and abs(sw - dw) < 1e-9, f"{sz=}, {sw=}"
    assert abs(sv) < 1e-12, f"name token gradient {sv=}"
    expected_dw = {0.0: 0.125, -6.0: 6.18e-4}[z]
    assert abs(dw - expected_dw) < 1e-6, f"{dw=}"
    if z == 0:
        assert abs(dz - 0.125) < 1e-9, f"{dz=}"
    print(f"tokens {z} {w}: gradients {dz:.6g} {dw:.6g}, name {abs(sv):.6f}")

# Worked numbers for PPO: generalized advantage and three clipped terms.
# The first error is the 1.6 of the temporal-difference step. The next move
# misses (reward 0) and reaches a state also valued at 4, where the rollout
# is cut off.
delta2 = 0 + 0.9 * 4 - 4
gae = 1.6 + 0.9 * 0.5 * delta2  # lambda = 0.5
gae_full = 1.6 + 0.9 * 1.0 * delta2  # lambda = 1
assert abs(delta2 + 0.4) < 1e-12, f"{delta2=}"
assert abs(gae - 1.42) < 1e-12, f"{gae=}"
assert abs(gae_full - 1.24) < 1e-12, f"{gae_full=}"
two_step_return = 1 + 0.9 * 0 + 0.9**2 * 4
assert abs(two_step_return - 4.24) < 1e-12, f"{two_step_return=}"
assert abs(gae_full - (two_step_return - 3)) < 1e-12, f"{gae_full=}"


def ppo_term(rho, adv, eps=0.2):
    return min(rho * adv, min(max(rho, 1 - eps), 1 + eps) * adv)


cases = [(1.1, 2.0, 2.2, 2.0), (1.5, 2.0, 2.4, 0.0), (0.7, -2.0, -1.6, 0.0), (1.3, -2.0, -2.6, -2.0)]
for rho, adv, value, slope in cases:
    h = 1e-6
    d = (ppo_term(rho + h, adv) - ppo_term(rho - h, adv)) / (2 * h)
    assert abs(ppo_term(rho, adv) - value) < 1e-12, f"{rho=}, {adv=}"
    assert abs(d - slope) < 1e-6, f"{rho=}, {adv=}, {d=}"
    print(
        f"PPO ratio {rho}, advantage {adv:+}: term {ppo_term(rho, adv):.1f}, slope {d:.1f}"
    )
print(f"second temporal-difference error {delta2:+.1f}")
print(f"generalized advantage {gae:.2f} with lambda 0.5, {gae_full:.2f} with lambda 1")
print(f"two-step return {two_step_return:.2f} minus value 3 gives {two_step_return - 3:.2f}")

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
