# SPDX-License-Identifier: MIT
"""Lab 27. Compare reward gradients, preference fitting and hill climbing.

Try: Set STEPS to 80. How far apart do the two reward runs end up?
"""
from math import exp, log

import numpy as np

STEPS = 40

def sigmoid(z):
    return 1/(1+exp(-z))

def reward_gradient(z, baseline, rewards):
    p = sigmoid(z)
    return p*(rewards[0]-baseline)*(1-p)+(1-p)*(rewards[1]-baseline)*(-p)

tie = reward_gradient(log(3), 0.5, (1.0, 1.0))
assert abs(tie) < 1e-12, f"{tie=}"
for b in (-2., 0., .25, .75, 3.):
    g = reward_gradient(log(3), b, (1.,0.))
    variance = .75*((1-b)*.25-g)**2 + .25*(b*.75-g)**2
    print(f"baseline {b}, gradient {g:.4f}, variance {variance:.6f}")
    assert abs(variance - 3 / 16 * (b - 0.25) ** 2) < 1e-12, f"{variance=}, {b=}"
    assert abs(g - 3 / 16) < 1e-12, f"{g=}"

# Sample REINFORCE with a fixed seed. Each draw gives (R - b) times the log
# derivative: 1 - p = 0.25 for A, -p = -0.75 for B.
rng = np.random.default_rng(27)
drew_a = rng.random(20000) < 0.75
for b in (0., .25, .75):
    estimates = np.where(drew_a, (1 - b) * .25, (0 - b) * (-.75))
    mean, var = estimates.mean(), estimates.var()
    print(f"sampled baseline {b}, mean {mean:.4f}, variance {var:.4f}")
    assert abs(mean - 3 / 16) < 0.005, f"{mean=}, {b=}"
    assert abs(var - 3 / 16 * (b - 0.25) ** 2) < 0.002, f"{var=}, {b=}"

# Sampled training: 2,000 seeded runs of 40 REINFORCE steps from even odds.
# The baseline leaves the average path alone but changes the spread.
spread = {}
for b in (.25, .75):
    rng = np.random.default_rng(27)
    zs = np.zeros(2000)
    for step in range(40):
        ps = 1 / (1 + np.exp(-zs))
        drew = rng.random(2000) < ps
        zs += .5 * (drew - b) * np.where(drew, 1 - ps, -ps)
    final = 1 / (1 + np.exp(-zs))
    spread[b] = final.std()
    print(f"sampled runs, baseline {b}: mean success {final.mean():.3f}, spread {final.std():.3f}")
    assert abs(final.mean() - .938) < .01, f"{final.mean()=}, {b=}"
assert spread[.75] > 3 * spread[.25], f"{spread=}"
assert abs(spread[.25] - .005) < .001 and abs(spread[.75] - .021) < .001, f"{spread=}"

# A is correct. The flawed checker prefers B. DPO uses a fixed A>B pair.
for method in ("exact", "flawed", "preference"):
    z = 0.
    no_baseline = 0.
    for step in range(STEPS):
        if method == "preference":
            beta, z_ref = 1.,0.
            grad = beta*sigmoid(-beta*(z-z_ref))
        else:
            rewards = (1.,0.) if method=="exact" else (0.,1.)
            grad = reward_gradient(z, .5, rewards)
            no_baseline += .5 * reward_gradient(no_baseline, 0., rewards)
        if step == 0:
            assert grad == {"exact": .25, "flawed": -.25, "preference": .5}[method], grad
        z += .5*grad
        if method != "preference":
            assert abs(sigmoid(z) - sigmoid(no_baseline)) < 1e-12, (method, step, z, no_baseline)
    print(f"{method} true success probability {sigmoid(z):.6f}")
    if STEPS == 40:
        assert round(sigmoid(z), 3) == {'exact': 0.938, 'flawed': 0.062, 'preference': 0.949}[method], f"{z=}"
        if method == "flawed":
            assert round(1 - sigmoid(z), 3) == 0.938, f"checker score {1 - sigmoid(z)=}"

# Soft preferences: A wins a fraction f = sigmoid(1) of the recorded pairs,
# the rate that rewards 1 and 0 imply. DPO then stops at the KL optimum.
f, z = sigmoid(1.), 0.
for step in range(400):
    z += .5 * (f - sigmoid(z))  # minus the slope of the soft DPO loss
print(f"soft preference {f:.3f} gives probability {sigmoid(z):.3f}")
assert abs(sigmoid(z) - exp(1) / (exp(1) + 1)) < 1e-9, f"{z=}"

# Two-token extension. C first means "compare the numbers", S means skip it;
# L after C means "return the larger", F "return the first". After S the
# program returns input 1 or input 2 at random (S1, S2) and fails one order.
# Only CL pays.
def path_probs(z, w):
    p, q = sigmoid(z), sigmoid(w)
    return {"CF": p*(1-q), "CL": p*q, "S1": (1-p)/2, "S2": (1-p)/2}


def score_function(z, w):
    """Sequence REINFORCE: sum over paths of P(path) R(path) times the sum of
    per-token log derivatives with respect to z and w."""
    p, q = sigmoid(z), sigmoid(w)
    dlog = {"CF": (1-p, -q), "CL": (1-p, 1-q), "S1": (-p, 0.), "S2": (-p, 0.)}
    probs = path_probs(z, w)
    reward = {"CF": 0., "CL": 1., "S1": 0., "S2": 0.}
    return tuple(sum(probs[k]*reward[k]*dlog[k][i] for k in probs) for i in (0, 1))


def expected(z, w):
    p, q = sigmoid(z), sigmoid(w)
    paths = {"CF": p*(1-q), "CL": p*q, "S1": (1-p)/2, "S2": (1-p)/2}
    assert abs(sum(paths.values()) - 1) < 1e-12, f"{paths=}"
    return paths["CL"]

for z, w in [(0., 0.), (-6., 0.)]:
    h = 1e-5
    dz = (expected(z+h,w)-expected(z-h,w))/(2*h)
    dw = (expected(z,w+h)-expected(z,w-h))/(2*h)
    p, q = sigmoid(z), sigmoid(w)
    assert abs(dz - p * (1 - p) * q) < 1e-09, f"{dz=}, {q=}"
    assert abs(dw - p * q * (1 - q)) < 1e-09, f"{dw=}, {p=}"
    sz, sw = score_function(z, w)
    assert abs(sz - dz) < 1e-9 and abs(sw - dw) < 1e-9, f"{sz=}, {sw=}"
    expected_dw = {0.: .125, -6.: 6.18e-4}[z]
    assert abs(dw - expected_dw) < 1e-6, f"{dw=}"
    if z == 0:
        assert abs(dz - .125) < 1e-9, f"{dz=}"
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
    assert path == target, f"{path=}, {target=}"
    print("A tickets out of four", path, "checker", [checker(k) for k in path],
          "passes both tests", [comparison_share(k) for k in path])

# Select the better of two independent proposals. Fitting the winner
# distribution exactly is possible here because there are only two choices.
p = .5
for expected_share in (.75, .9375):
    pairs = [(a, b, pa*pb) for a, pa in [('A', p), ('B', 1-p)]
             for b, pb in [('A', p), ('B', 1-p)]]
    winner_share = sum(mass for a, b, mass in pairs if 'A' in (a, b))
    assert winner_share == 1 - (1 - p) ** 2 == expected_share, f"{winner_share=}"
    print("Before fitting", p, "after fitting pair winners", winner_share)
    # Fit the log odds so a new single draw has the winners' distribution.
    z_fit = log(winner_share / (1 - winner_share))
    assert abs(z_fit - log(3 if p == 0.5 else 15)) < 1e-12, f"{z_fit=}, {p=}"
    assert abs(sigmoid(z_fit) - winner_share) < 1e-12, f"{winner_share=}"
    p = winner_share

# Each bit toggles one of two changes. A joint change can cross a valley.
tests_passed = {(0, 0): 3, (1, 0): 2, (0, 1): 2, (1, 1): 4}
def flip_one(bits):
    a, b = bits
    return [(1-a, b), (a, 1-b)]

assert climb((0, 0), flip_one, tests_passed.get) == [(0, 0)], f"{tests_passed=}"
assert climb((0, 0), lambda bits: list(tests_passed), tests_passed.get) == [(0, 0), (1, 1)], f"{tests_passed=}"
print("single edits stop at", climb((0, 0), flip_one, tests_passed.get)[-1],
      "with 3 tests; pairs of edits reach (1, 1) with 4")

# Worked numbers from the chapter: PPO clipping, GRPO advantages, KL estimate.
def ppo_term(rho, adv, eps=.2):
    return min(rho * adv, min(max(rho, 1 - eps), 1 + eps) * adv)

assert abs(ppo_term(1.5, 2.) - 2.4) < 1e-12 and abs(ppo_term(.7, -2.) + 1.6) < 1e-12
scores = np.array([1., 0., 0., 1.])
assert np.allclose((scores - scores.mean()) / scores.std(), [1, -1, -1, 1])
assert np.allclose(np.abs((scores - scores.mean()) / scores.std(ddof=1)), 0.866, atol=5e-4)
kl = .8 - log(.8) - 1
assert round(kl, 3) == .023, f"{kl=}"
print(f"PPO clip 2.4 and -1.6, GRPO advantages +-1 and +-0.866, KL estimate {kl:.3f}")
