# SPDX-License-Identifier: MIT
"""Lab 05. Deterministic recall, a bias against the reversal, temperature,
exact Boltzmann gradients with and without a hidden unit, and a small
Boltzmann machine that learns three-square parity.

Try: Which two-error cues will visits in the order 2, 1, 4, 3 repair?
In the loop over all 16 cues, add these lines just after computing distance:
        if distance == 2:
            print(cue, "->", recall(W, cue, order=[1, 0, 3, 2])[0])
"""

from itertools import product
import numpy as np


def energy(W, s, b=None):
    b = np.zeros(len(s)) if b is None else b
    return float(-0.5 * s @ W @ s - b @ s)


def recall(W, cue, order=None, b=None):
    """Visit units in order, flip any unit whose field disagrees, until a sweep changes nothing."""
    if order is None:
        order = range(len(cue))
    b = np.zeros(len(cue)) if b is None else b
    s = cue.copy()
    trace = [energy(W, s, b)]
    for _ in range(100):
        previous = s.copy()
        for i in order:
            f = W[i] @ s + b[i]
            if f != 0 and np.sign(f) != s[i]:
                s[i] *= -1
                trace.append(energy(W, s, b))
                assert trace[-1] < trace[-2], f"{trace[-1]=}"
        if np.array_equal(previous, s):
            return s, trace
    raise RuntimeError("No convergence")


def log_prob(w):
    p = np.array([a * b for a, b in product((-1, 1), repeat=2)])
    return w - np.log(np.exp(w * p).sum())  # log P(+,+)


def hidden_model(w, u):
    """Visible v1, v2 and hidden h, energy -w v1 h - u v2 h, temperature 1."""
    states = np.array(list(product((-1, 1), repeat=3)))  # columns v1, v2, h
    v1, v2, h = states.T
    weights = np.exp(w * v1 * h + u * v2 * h)
    return states, weights / weights.sum()


def log_prob_hidden(w, u, v):
    states, p = hidden_model(w, u)
    match = (states[:, 0] == v[0]) & (states[:, 1] == v[1])
    return np.log(p[match].sum())


if __name__ == "__main__":
    xi = np.array([1, -1, 1, -1])
    W = np.outer(xi, xi) / len(xi)
    np.fill_diagonal(W, 0)
    # The energy of every state depends only on the number m of wrong bits.
    for bits in product((-1, 1), repeat=4):
        s = np.array(bits)
        m = np.count_nonzero(s != xi)
        assert np.isclose(energy(W, s), (4 - (4 - 2 * m) ** 2) / 8), f"{m=}"
    print("E(m) for m = 0..4:", [(4 - (4 - 2 * m) ** 2) / 8 for m in range(5)])
    for i in range(4):
        cue = xi.copy()
        cue[i] *= -1
        result, trace = recall(W, cue)
        print(cue, "->", result, "energies", trace)
        assert np.array_equal(result, xi), f"{result=}"
        assert np.allclose(trace, [0, -1.5]), f"{trace=}"
    cue = xi.copy()
    cue[:2] *= -1
    for order, expected in [(range(4), xi), (range(3, -1, -1), -xi)]:
        result, trace = recall(W, cue, order)
        print("Two errors, first visit", order[0] + 1, "->", result, "energies", trace)
        assert np.array_equal(result, expected), f"{result=}"
        assert trace[-1] == -1.5, f"{trace[-1]=}"
    # Compare the two sweep directions for every possible cue.
    outcomes = [[] for _ in range(5)]
    most_flips = 0
    for bits in product((-1, 1), repeat=4):
        cue = np.array(bits)
        distance = np.count_nonzero(cue != xi)
        row = []
        for order in (range(4), range(3, -1, -1)):
            result, trace = recall(W, cue, order)
            assert trace[-1] == -1.5, f"{trace[-1]=}"
            most_flips = max(most_flips, len(trace) - 1)
            row.append(np.array_equal(result, xi))
        outcomes[distance].append(row)
    print("Errors | cues | recovered forward | recovered backward | changed")
    for d, rows in enumerate(outcomes):
        forward, backward = np.array(rows).T
        changed = np.count_nonzero(forward != backward)
        print(d, len(rows), forward.sum(), backward.sum(), changed, sep=" | ")
        assert (
            forward.sum() == backward.sum() == [1, 4, 3, 0, 0][d]
        ), f"{forward.sum()=}"
        assert changed == (4 if d == 2 else 0), f"{changed=}"
    # Flip bound (E_max - E_min) / (2a) against the largest count actually seen.
    energies = [energy(W, np.array(bits)) for bits in product((-1, 1), repeat=4)]
    fields = [
        abs(W[i] @ np.array(bits))
        for bits in product((-1, 1), repeat=4)
        for i in range(4)
    ]
    a = min(f for f in fields if f > 0)
    bound = (max(energies) - min(energies)) / (2 * a)
    print(f"flip bound {bound:.0f}, most flips seen {most_flips}")
    assert np.isclose(a, 0.25) and np.isclose(bound, 4), f"{a=}, {bound=}"
    assert most_flips == 2, f"{most_flips=}"
    # A bias b = c * xi separates the picture from its reversal.
    for c, reversal_stable in [(0.1, True), (0.8, False)]:
        b = c * xi
        e_picture, e_reversal = energy(W, xi, b), energy(W, -xi, b)
        result, _ = recall(W, -xi, b=b)
        print(
            f"bias {c}: picture {e_picture:.1f}, reversal {e_reversal:.1f}, reversal ->",
            result,
        )
        assert np.isclose(e_picture, -1.5 - 4 * c) and np.isclose(
            e_reversal, -1.5 + 4 * c
        )
        assert np.array_equal(result, -xi) == reversal_stable, f"{result=}"
    result, _ = recall(W, np.array([-1, 1, -1, -1]), b=0.1 * xi)  # the cue 0100
    print("0100 with bias 0.1 ->", result)
    assert np.array_equal(result, -xi), f"{result=}"
    # Updating all four units of 0110 from one snapshot gives a 2-cycle.
    cue = np.array([-1, 1, 1, -1])
    once = np.sign(W @ cue)
    assert np.array_equal(once, -cue) and np.array_equal(
        np.sign(W @ once), cue
    ), f"{once=}"
    print("parallel from 0110:", cue, "->", once, "->", np.sign(W @ once))
    # Three 8-square pictures and a stable mixture that nobody stored.
    pictures = np.array(
        [
            [1, 1, -1, -1, 1, 1, 1, 1],
            [1, 1, 1, 1, -1, -1, 1, 1],
            [1, 1, 1, 1, 1, 1, -1, -1],
        ]
    )
    W8 = (pictures.T @ pictures - 3 * np.eye(8)) / 8
    mixture = np.sign(pictures.sum(axis=0))
    assert np.array_equal(mixture, np.ones(8)), f"{mixture=}"
    for x in pictures:
        assert np.array_equal(recall(W8, x)[0], x) and np.isclose(energy(W8, x), -2.5)
    assert np.all(W8 @ mixture * mixture > 0) and np.isclose(energy(W8, mixture), -1.5)
    result, trace = recall(W8, np.array([1, 1, -1, 1, 1, 1, 1, 1]))  # cue 11011111
    print(
        "8 squares: pictures at -2.5, mixture at -1.5; 11011111 ->",
        result,
        "energies",
        trace,
    )
    assert np.array_equal(result, mixture) and trace == [
        -1.25,
        -1.5,
    ], f"{result=}, {trace=}"
    # Why: the pictures are orthogonal, square 3 hears votes -5, 3, 3, and at the
    # cue square 3's field is small while square 4's is large.
    assert np.array_equal(pictures @ pictures.T, 8 * np.eye(3)), "not orthogonal"
    votes = [x[2] * (x.sum() - x[2]) for x in pictures]
    assert votes == [-5, 3, 3] and np.isclose((W8 @ mixture)[2], 1 / 8), f"{votes=}"
    cue8 = np.array([1, 1, -1, 1, 1, 1, 1, 1])
    f3, f4 = (W8 @ cue8)[2], (W8 @ cue8)[3]
    assert np.isclose(f3, 1 / 8) and np.isclose(f4, -5 / 8), f"{f3=}, {f4=}"
    result, trace = recall(W8, cue8, order=[3, 0, 1, 2, 4, 5, 6, 7])
    print("square 4 visited first ->", result, "energies", trace)
    assert np.array_equal(result, pictures[0]) and trace == [-1.25, -2.5], f"{trace=}"
    ratio = np.exp(-(energy(W8, mixture) - energy(W8, pictures[0])) / 0.5)
    print(f"tau 0.5: mixture is {ratio:.3f} times as likely as each picture")
    assert np.isclose(ratio, np.exp(-2)), f"{ratio=}"
    # Gibbs sampling at tau 0.5 from the same cue: the sampler leaves the mixture.
    rng = np.random.default_rng(0)
    s, in_pictures, in_reversals, in_mixture, sweeps = cue8.copy(), 0, 0, 0, 2000
    for _ in range(sweeps):
        for i in range(8):
            s[i] = 1 if rng.random() < 1 / (1 + np.exp(-2 * (W8[i] @ s) / 0.5)) else -1
        in_pictures += any(np.array_equal(s, x) for x in pictures)
        in_reversals += any(np.array_equal(s, -x) for x in pictures)
        in_mixture += np.array_equal(s, mixture)
    shares = np.round(np.array([in_pictures, in_reversals, in_mixture]) / sweeps, 3)
    print("tau 0.5 Gibbs from 11011111: share in pictures, reversals, mixture", shares)
    assert np.array_equal(shares, [0.246, 0.232, 0.014]), f"{shares=}"
    # Exact equilibrium shares over all 256 states: reversals tie the pictures.
    S8 = np.array(list(product((-1, 1), repeat=8)))
    p8 = np.exp(0.5 * np.einsum("ki,ij,kj->k", S8, W8, S8) / 0.5)
    p8 /= p8.sum()
    landmarks = [pictures, -pictures, [mixture], [-mixture]]
    exact = [sum(p8[(S8 == t).all(axis=1)].sum() for t in group) for group in landmarks]
    exact = np.round(exact, 3)
    print("tau 0.5 exact: pictures, reversals, mixture, reversed mixture", exact)
    assert np.array_equal(exact, [0.247, 0.247, 0.011, 0.011]), f"{exact=}"
    nearest = np.min((S8[:, None, :] != np.vstack(landmarks)[None]).sum(axis=2), axis=1)
    near = p8[nearest <= 2].sum()
    print(f"tau 0.5 exact: {near:.3f} within two squares of these states")
    assert near > 0.985, f"{near=}"
    # Parallel versus sequential updates for two units that want to agree.
    W2 = np.array([[0, 1], [1, 0]])
    start = np.array([1, -1])
    step = np.sign(W2 @ start)
    assert np.array_equal(step, -start), f"{step=}"
    assert np.array_equal(np.sign(W2 @ step), start), f"{np.sign(W2 @ step)=}"
    result, trace = recall(W2, start)
    assert np.array_equal(result, [-1, -1]), f"{result=}"
    assert trace == [1.0, -1.0], f"{trace=}"
    print("sequential", result, "energies", trace)
    result, trace = recall(W2, start, order=[1, 0])
    assert np.array_equal(result, [1, 1]), f"{result=}"
    assert trace == [1.0, -1.0], f"{trace=}"
    print("second unit first", result, "energies", trace)
    result, trace = recall(np.zeros((2, 2)), start)
    assert np.array_equal(result, start), f"{result=}"
    assert trace == [0.0], f"{trace=}"
    # Temperature: probability of +1 for a field of 3/4.
    p_plus = [1 / (1 + np.exp(-2 * 0.75 / tau)) for tau in (0.25, 1, 10)]
    print("p(+1) at f = 3/4 for tau 0.25, 1, 10:", np.round(p_plus, 3))
    assert np.allclose(np.round(p_plus, 3), [0.998, 0.818, 0.537]), f"{p_plus=}"
    # Square 1 of 1110 has field 1/4: at tau 1 it stays black with probability 0.622.
    p_first = 1 / (1 + np.exp(-2 * 0.25))
    assert round(p_first, 3) == 0.622, f"{p_first=}"
    # Two visible spins: exact gradient and a finite-difference check.
    eps = 1e-5
    w = np.log(3) / 2
    numerical = (log_prob(w + eps) - log_prob(w - eps)) / (2 * eps)
    pairs = np.array([a * b for a, b in product((-1, 1), repeat=2)])
    weights = np.exp(w * pairs)
    correlation = (weights @ pairs) / weights.sum()
    assert np.isclose(correlation, 0.5), f"{correlation=}"
    assert np.isclose(numerical, 1 - correlation), f"{numerical=}"
    print(f"P(+,+) {np.exp(log_prob(w)):.3f}, log gradient {numerical:.3f}")
    assert np.isclose(np.exp(log_prob(w)), 3 / 8), f"{np.exp(log_prob(w))=}"
    assert np.isclose(numerical, 1 - np.tanh(w)), f"{numerical=}"
    assert np.isclose(numerical, 0.5), f"{numerical=}"
    # Gibbs sampling estimates the same free correlation.
    rng = np.random.default_rng(5)
    s = np.array([1, -1])
    total, burn_in, sweeps = 0.0, 100, 20000
    for sweep in range(burn_in + sweeps):
        for i in range(2):
            f = w * s[1 - i]
            s[i] = 1 if rng.random() < 1 / (1 + np.exp(-2 * f)) else -1
        if sweep >= burn_in:
            total += s[0] * s[1]
    gibbs = total / sweeps
    print(f"Gibbs estimate of <s1 s2> after {sweeps} sweeps: {gibbs:.3f}")
    assert abs(gibbs - 0.5) < 0.02, f"{gibbs=}"
    # One hidden unit h linked to both visible spins, no visible-visible link.
    states, p = hidden_model(w, w)
    v1, v2, hid = states.T
    p_match = p[v1 == v2].sum()
    p_pp = p[(v1 == 1) & (v2 == 1)].sum()
    observed = (v1 == 1) & (v2 == 1)
    clamped = (p[observed] @ (v1 * hid)[observed]) / p[observed].sum()
    assert np.isclose(clamped, np.tanh(2 * w)), f"{clamped=}"  # tanh(w + w)
    free = p @ (v1 * hid)
    numerical = (
        log_prob_hidden(w + eps, w, (1, 1)) - log_prob_hidden(w - eps, w, (1, 1))
    ) / (2 * eps)
    print(
        f"hidden unit: P(v1 = v2) {p_match:.3f}, P(+,+) {p_pp:.4f}, "
        f"clamped {clamped:.3f}, free {free:.3f}, gradient {numerical:.3f}"
    )
    assert np.isclose(p_match, 5 / 8) and np.isclose(
        p_pp, 5 / 16
    ), f"{p_match=}, {p_pp=}"
    assert np.isclose(clamped, 0.8) and np.isclose(free, 0.5), f"{clamped=}, {free=}"
    assert np.isclose(numerical, clamped - free), f"{numerical=}"
    # Observing (+1, -1) instead: the hidden unit's field is w - w = 0.
    observed = (v1 == 1) & (v2 == -1)
    clamped_mixed = (p[observed] @ (v1 * hid)[observed]) / p[observed].sum()
    numerical = (
        log_prob_hidden(w + eps, w, (1, -1)) - log_prob_hidden(w - eps, w, (1, -1))
    ) / (2 * eps)
    print(f"observe (+1, -1): clamped {clamped_mixed:.3f}, gradient {numerical:.3f}")
    assert np.isclose(clamped_mixed, 0) and np.isclose(numerical, -0.5), f"{numerical=}"
    # Learn three-square parity: 000, 110, 101, 011 (0 is -1, 1 is +1).
    even = np.array([[-1, -1, -1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]])
    states = np.array(list(product((-1, 1), repeat=4)))  # columns v1, v2, v3, h
    V, hid = states[:, :3], states[:, 3]
    pair_terms = np.stack([V[:, 0] * V[:, 1], V[:, 0] * V[:, 2], V[:, 1] * V[:, 2]], 1)
    hidden_terms = np.column_stack([V * hid[:, None], hid])  # 3 links to h, h's bias
    visible_terms = np.column_stack([V, pair_terms])  # 3 biases, 3 pair weights
    features = np.column_stack([hidden_terms, visible_terms])
    rows = [np.flatnonzero((V == x).all(axis=1)) for x in even]

    def averages(theta):
        """Clamped and free averages of every feature, by exact enumeration."""
        p = np.exp(features @ theta)
        p /= p.sum()
        q = np.zeros_like(p)
        for r in rows:  # each training picture, hidden unit drawn from p(h | v)
            q[r] = p[r] / p[r].sum() / len(even)
        return q @ features, p @ features, p[np.concatenate(rows)].sum()

    # Without the hidden unit, biases and pair rules start with nothing to learn.
    # At all-zero weights h is a fair coin in both phases, so no average differs.
    clamped_v, free_v, _ = averages(np.zeros(10))
    assert np.allclose(clamped_v, free_v), f"{clamped_v - free_v=}"
    theta = np.zeros(10)
    theta[:3] = 0.5  # the three hidden links start at 0.5, all else at 0
    start = averages(theta)[2]
    for _ in range(500):
        clamped_v, free_v, _ = averages(theta)
        theta += 0.5 * (clamped_v - free_v)
    learned = averages(theta)[2]
    print(f"parity: even pictures hold {start:.3f} before, {learned:.3f} after 500 steps")
    assert np.isclose(start, 0.5) and round(learned, 3) == 0.976, f"{start=}, {learned=}"
    # The learned rules: hidden links and bias near 4.25, everything visible near -2.
    print(f"parity: hidden links and bias {theta[:4].round(2)}, visible biases and pairs {theta[4:].round(2)}")
    assert np.allclose(theta[:4], 4.25, atol=0.01), f"{theta[:4]=}"
    assert np.allclose(theta[4:], -2, atol=0.01), f"{theta[4:]=}"
    log_weight = {
        tuple(x): np.log(np.exp(features[(V == x).all(axis=1)] @ theta).sum())
        for x in product((-1, 1), repeat=3)
    }
    even_logs = [log_weight[tuple(x)] for x in even]
    one_black = [log_weight[x] for x in [(1, -1, -1), (-1, 1, -1), (-1, -1, 1)]]
    all_black = log_weight[1, 1, 1]
    assert np.allclose(even_logs, 8.5, atol=0.05), f"{even_logs=}"
    assert np.allclose(one_black, 4.7, atol=0.05), f"{one_black=}"
    assert np.isclose(all_black, 5.0, atol=0.05), f"{all_black=}"
    assert np.exp(min(even_logs) - max(*one_black, all_black)) > 30
    # Generate: Gibbs-sample the trained machine and count even samples.
    rng = np.random.default_rng(0)
    pair_index = [(0, 1), (0, 2), (1, 2)]
    J = np.zeros((4, 4))  # symmetric couplings, units v1, v2, v3, h
    J[:3, 3] = J[3, :3] = theta[:3]
    for k, (i, j) in enumerate(pair_index):
        J[i, j] = J[j, i] = theta[7 + k]
    bias = np.append(theta[4:7], theta[3])
    s, even_count, burn_in, samples = np.ones(4), 0, 200, 20000
    for sweep in range(burn_in + samples):
        for i in range(4):
            f = J[i] @ s + bias[i]
            s[i] = 1 if rng.random() < 1 / (1 + np.exp(-2 * f)) else -1
        if sweep >= burn_in:
            even_count += np.count_nonzero(s[:3] == 1) % 2 == 0
    sampled = even_count / samples
    print(f"parity: {sampled:.3f} of {samples} Gibbs samples are even after {burn_in} burn-in sweeps")
    assert round(sampled, 3) == 0.976 and abs(sampled - learned) < 0.01, f"{sampled=}, {learned=}"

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
