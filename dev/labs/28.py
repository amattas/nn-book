# SPDX-License-Identifier: MIT
"""Lab 28. Compare preference fitting, keeping winners and a broken checker.

Try: Set STEPS to 80. How far apart do the two reward runs end up?
"""
from math import exp, log

import numpy as np

STEPS = 40


def sigmoid(z):
    return 1 / (1 + exp(-z))


# One exchange, five tokens: two in the request, two in the answer, one end token.
# Pretraining scores every token. SFT scores the answer and its end token.
token_loss = -np.log([0.1, 0.5, 0.05, 0.5, 0.2])
masks = {
    "pretraining": [1, 1, 1, 1, 1],
    "SFT": [0, 0, 1, 1, 1],
    "SFT without the end token": [0, 0, 1, 1, 0],
}
averages = {name: np.average(token_loss, weights=m) for name, m in masks.items()}
assert np.allclose(list(averages.values()), [1.659, 1.766, 1.844], atol=5e-4), averages
print("Average token loss: " + ", ".join(f"{k} {v:.3f}" for k, v in averages.items()))

# Hallucination: 0.9 spread over 365 dates, 0.1 on "I don't know".
wrong_date = 0.9 * 364 / 365
assert round(wrong_date, 3) == 0.898, f"{wrong_date=}"
print(f"Sampled answer names a wrong date with probability {wrong_date:.3f}")


# One point if right, minus c if wrong, zero for "I don't know".
def answer_value(p, c):
    return p - c * (1 - p)


answer_table = {
    0: [0.2, 0.6, 0.9],
    1: [-0.6, 0.2, 0.8],
    3: [-2.2, -0.6, 0.6],
}
for c, expected in answer_table.items():
    values = [answer_value(p, c) for p in (0.2, 0.6, 0.9)]
    threshold = c / (1 + c)
    assert np.allclose(values, expected), f"{c=}, {values=}"
    assert abs(answer_value(threshold, c)) < 1e-12, f"{c=}, {threshold=}"
    print(
        f"Penalty {c}: answering at 0.2, 0.6, 0.9 earns "
        + ", ".join(f"{v:.1f}" for v in values)
        + f"; answer above {threshold:.2f}"
    )
# Percent right and wrong on SimpleQA, from Kalai et al. (2026).
mini, o4 = (16.0, 20.8), (20.6, 76.8)
net = [right - wrong for right, wrong in (mini, o4)]
tie = (o4[0] - mini[0]) / (o4[1] - mini[1])
assert np.allclose(net, [-4.8, -56.2]) and round(tie, 3) == 0.082, f"{net=}, {tie=}"
print(f"Penalty 1: GPT-5-mini {net[0]:.1f}, o4-mini {net[1]:.1f}; tie at {tie:.3f}")

# Bradley--Terry: scores 2 and 1 for the two captions.
pick = sigmoid(2 - 1)
loss = -log(pick)
assert round(pick, 3) == 0.731 and round(loss, 3) == 0.313, f"{pick=}, {loss=}"
print(f"Bradley-Terry pick probability {pick:.3f}, loss {loss:.3f}")

# Penalized rewards with beta 0.1: score 2 with summed log ratio 0.5,
# and score 2.2 with summed log ratio 3. The penalty reverses the order.
BETA_KL = 0.1
near = 2 - BETA_KL * 0.5
drift = 2.2 - BETA_KL * 3
assert abs(near - 1.95) < 1e-12 and abs(drift - 1.9) < 1e-12, f"{near=}, {drift=}"
assert near > drift, f"{near=}, {drift=}"
print(
    f"Penalized rewards {round(near, 2):g} near the reference, {round(drift, 2):g} after drifting"
)
# DPO loss for A over B when A falls from 0.4 to 0.3 and B from 0.2 to 0.1,
# with beta 1 and a fixed reference that gives A and B equal probability.
before, after = -log(sigmoid(log(0.4 / 0.2))), -log(sigmoid(log(0.3 / 0.1)))
assert after < before, f"{before=}, {after=}"
assert round(before, 3) == 0.405 and round(after, 3) == 0.288, f"{before=}, {after=}"
print(f"DPO loss {before:.3f} before training, {after:.3f} after")


# A function should return the larger of two numbers. A compares them;
# B always returns the first. A is correct. The flawed checker prefers B.
# DPO uses a fixed A>B pair.
def reward_gradient(z, baseline, rewards):
    p = sigmoid(z)
    return p * (rewards[0] - baseline) * (1 - p) + (1 - p) * (rewards[1] - baseline) * (
        -p
    )


for method in ("exact", "flawed", "preference"):
    z = 0.0
    no_baseline = 0.0
    for step in range(STEPS):
        if method == "preference":
            beta, z_ref = 1.0, 0.0
            grad = beta * sigmoid(-beta * (z - z_ref))
        else:
            rewards = (1.0, 0.0) if method == "exact" else (0.0, 1.0)
            grad = reward_gradient(z, 0.5, rewards)
            no_baseline += 0.5 * reward_gradient(no_baseline, 0.0, rewards)
        if step == 0:
            assert (
                grad == {"exact": 0.25, "flawed": -0.25, "preference": 0.5}[method]
            ), grad
        z += 0.5 * grad
        if method != "preference":
            assert abs(sigmoid(z) - sigmoid(no_baseline)) < 1e-12, (
                method,
                step,
                z,
                no_baseline,
            )
    print(f"{method} true success probability {sigmoid(z):.6f}")
    if STEPS == 40:
        assert (
            round(sigmoid(z), 3)
            == {"exact": 0.938, "flawed": 0.062, "preference": 0.949}[method]
        ), f"{z=}"
        if method == "flawed":
            assert round(1 - sigmoid(z), 3) == 0.938, f"checker score {1 - sigmoid(z)=}"

# Soft preferences: A wins a fraction f = sigmoid(1) of the recorded pairs,
# the rate that rewards 1 and 0 imply. DPO then stops at the KL optimum.
f, z = sigmoid(1.0), 0.0
for step in range(400):
    z += 0.5 * (f - sigmoid(z))  # minus the slope of the soft DPO loss
print(f"soft preference {f:.3f} gives probability {sigmoid(z):.3f}")
assert abs(sigmoid(z) - exp(1) / (exp(1) + 1)) < 1e-9, f"{z=}"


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
    return [j for j in (k - 1, k + 1) if 0 <= j <= 4]


def comparison_share(k):
    return k / 4


def reversed_reward(k):
    return 1 - comparison_share(k)


for checker, target in [
    (comparison_share, [2, 3, 4]),
    (reversed_reward, [2, 1, 0]),
    (lambda k: 1, [2]),
]:
    path = climb(2, nearby, checker)
    assert path == target, f"{path=}, {target=}"
    print(
        "A tickets out of four",
        path,
        "checker",
        [checker(k) for k in path],
        "passes both tests",
        [comparison_share(k) for k in path],
    )
# When both functions earn a point, the expected gradient vanishes too.
for b in (0.0, 0.5):
    assert abs(reward_gradient(0.0, b, (1.0, 1.0))) < 1e-12, f"{b=}"

# Select the better of two independent proposals. Fitting the winner
# distribution exactly is possible here because there are only two choices.
p = 0.5
for expected_share in (0.75, 0.9375):
    pairs = [
        (a, b, pa * pb)
        for a, pa in [("A", p), ("B", 1 - p)]
        for b, pb in [("A", p), ("B", 1 - p)]
    ]
    winner_share = sum(mass for a, b, mass in pairs if "A" in (a, b))
    assert winner_share == 1 - (1 - p) ** 2 == expected_share, f"{winner_share=}"
    print("Before fitting", p, "after fitting pair winners", winner_share)
    # Fit the log odds so a new single draw has the winners' distribution.
    z_fit = log(winner_share / (1 - winner_share))
    assert abs(z_fit - log(3 if p == 0.5 else 15)) < 1e-12, f"{z_fit=}, {p=}"
    assert abs(sigmoid(z_fit) - winner_share) < 1e-12, f"{winner_share=}"
    p = winner_share

# One small step of fitting single-draw winners follows grad J / J.
p = 0.75
fit_step = 1 - p  # every winner is A; slope of log p with respect to z
assert abs(fit_step - reward_gradient(log(3), 0.0, (1.0, 0.0)) / p) < 1e-12
print(f"fitting winners at p = 0.75 moves z by {fit_step:.2f} per unit step")

# Each bit toggles one of two changes. A joint change can cross a valley.
tests_passed = {(0, 0): 3, (1, 0): 2, (0, 1): 2, (1, 1): 4}


def flip_one(bits):
    a, b = bits
    return [(1 - a, b), (a, 1 - b)]


assert climb((0, 0), flip_one, tests_passed.get) == [(0, 0)], f"{tests_passed=}"
assert climb((0, 0), lambda bits: list(tests_passed), tests_passed.get) == [
    (0, 0),
    (1, 1),
], f"{tests_passed=}"
print(
    "single edits stop at",
    climb((0, 0), flip_one, tests_passed.get)[-1],
    "with 3 tests; pairs of edits reach (1, 1) with 4",
)

# GRPO advantages and the per-token KL estimate.
scores = np.array([1.0, 0.0, 0.0, 1.0])
assert np.allclose((scores - scores.mean()) / scores.std(), [1, -1, -1, 1])
assert np.allclose(
    np.abs((scores - scores.mean()) / scores.std(ddof=1)), 0.866, atol=5e-4
)
kl = 0.8 - log(0.8) - 1
assert round(kl, 3) == 0.023, f"{kl=}"
print(f"GRPO advantages +-1 and +-0.866, KL estimate {kl:.3f}")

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
