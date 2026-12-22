# SPDX-License-Identifier: MIT
"""Lab 01. Which questions survive when we throw away the times?

Try: Change range(3) to range(4). Predict how many orders and gaps each
encoding gets right. Run the script and see which assertion fails. Then
restore the three slots and try GAP = 1. Why do the counts stay the same?
"""

GAP = 2
slots = range(3)
examples = []
for click in slots:
    for flash in slots:
        if click != flash:
            examples.append((click, flash))


def ceiling(encode, question, recordings=examples):
    """Count how many answers the best guess for each saved value gets right."""
    groups = {}
    for click, flash in recordings:
        key = encode(click, flash)
        if key not in groups:
            groups[key] = {True: 0, False: 0}
        answer = question(click, flash)
        groups[key][answer] += 1

    total = 0
    for counts in groups.values():
        total += max(counts.values())
    return total


def click_first(c, f):
    return c < f


def has_gap(c, f):
    return abs(c - f) == GAP


def counts(c, f):
    return (1, 1)


def both_times(c, f):
    return (c, f)


def click_time(c, f):
    return c


def flash_in_slot_two(c, f):
    return f == 2


def train_perceptron(recordings):
    """Start at zero weights and correct each mistake by adding or subtracting the times."""
    w = [0, 0]
    mistakes = []
    for sweep in range(1, 11):
        before = len(mistakes)
        for c, f in recordings:
            says_yes = w[0] * c + w[1] * f >= 0
            if says_yes != click_first(c, f):
                sign = 1 if click_first(c, f) else -1
                w = [w[0] + sign * c, w[1] + sign * f]
                mistakes.append((c, f))
        if len(mistakes) == before:
            return w, mistakes, sweep
    raise RuntimeError("no clean sweep in ten passes")


def chain(w1, w2, x=2, y=1):
    """Two scalar stages h = w1 x and y_hat = w2 h, with loss r^2 / 2."""
    h = w1 * x
    y_hat = w2 * h
    r = y_hat - y
    return y_hat, r * r / 2, r * w2 * x, r * h


def relu(z):
    return max(0, z)


if __name__ == "__main__":
    n = len(examples)
    positives = sum(c < f for c, f in examples)
    assert positives == n // 2, f"{positives} of {n} start with a click"

    checks = []
    # Save the two counts, just the order, or both times.
    for name, encode, expected in [
        ("Counts", counts, (3, 4)),
        ("Order bit", click_first, (6, 4)),
        ("Times", both_times, (6, 6)),
    ]:
        order = ceiling(encode, click_first)
        gap = ceiling(encode, has_gap)
        print(f"{name}: at best {order}/{n} orders right, {gap}/{n} right for a {GAP}-step gap")
        checks.append((name, order, gap, expected))

    for name, order, gap, expected in checks:
        assert order == expected[0], f"{name}: got {order}/{n} orders right"
        if GAP in (1, 2):
            assert gap == expected[1], f"{name}: got {gap}/{n} gaps right"
    if GAP not in (1, 2):
        print(f"No expected gap scores for GAP = {GAP}; gap checks skipped.")

    for name, encode in [("Click time only", click_time),
                         ("Flash in slot 2 only", flash_in_slot_two)]:
        right = ceiling(encode, click_first)
        print(f"{name}: at best {right}/{n} orders right")
        assert right == 5, f"{name}: got {right}/{n} orders right"

    split = [click_first(c, f) for c, f in examples if c == 1]
    assert sorted(split) == [False, True], f"orders with click in slot 1: {split}"
    last = [click_first(c, f) for c, f in examples if flash_in_slot_two(c, f)]
    other = [click_first(c, f) for c, f in examples if not flash_in_slot_two(c, f)]
    assert last == [True, True], f"orders with flash in slot 2: {last}"
    assert sorted(other) == [False, False, False, True], f"other orders: {other}"

    assert not click_first(*examples[-1]), f"expected flash first in {examples[-1]}"
    unbalanced = ceiling(counts, click_first, examples[:-1])
    assert unbalanced == 3, f"got {unbalanced}/{n - 1} orders right"
    assert ceiling(has_gap, has_gap) == n, "the gap bit alone answers the gap question"

    weights, bias = (-1, 1), 0
    for c, f in examples:
        score = weights[0] * c + weights[1] * f + bias
        assert (score >= 0) == click_first(c, f), f"score {score} for {(c, f)}"
    tie = weights[0] * 1 + weights[1] * 1 + bias
    assert tie >= 0, f"a tied score of {tie} should pass the inclusive test"
    assert not tie > 0, f"a tied score of {tie} should fail the strict test"

    # Rosenblatt-style corrections from zero weights, one recording at a time.
    w, mistakes, sweeps = train_perceptron(examples)
    print(f"Perceptron: mistakes on {mistakes}, final weights {tuple(w)} after {sweeps} passes")
    assert mistakes == [(1, 0), (1, 2), (2, 0)], f"mistakes {mistakes}"
    assert w == [-2, 2] and sweeps == 2, f"weights {w} after {sweeps} passes"

    # The chain rule on the difference x = f - c = 2, target 1 (click first).
    y_hat, loss, dw1, dw2 = chain(1, 1.5)
    assert (y_hat, loss, dw1, dw2) == (3, 2, 6, 4), (y_hat, loss, dw1, dw2)
    nudged = chain(1.01, 1.5)[1]
    assert abs((nudged - loss) - 0.06) < 0.001, f"nudge raised the loss by {nudged - loss}"
    y_step, loss_step = chain(1 - 0.1 * dw1, 1.5)[:2]
    assert abs(y_step - 1.2) < 1e-9 and abs(loss_step - 0.02) < 1e-9, (y_step, loss_step)
    y_both, loss_both = chain(1 - 0.1 * dw1, 1.5 - 0.1 * dw2)[:2]
    assert abs(y_both - 0.88) < 1e-9 and abs(loss_both - 0.0072) < 1e-9, (y_both, loss_both)
    stuck = chain(1, 0)
    assert stuck[2] == 0 and stuck[3] == -2, f"slopes with w2 = 0: {stuck[2:]}"
    w1_step = 1 - 0.1 * dw1
    assert abs(w1_step - 0.4) < 1e-9, f"first weight after one step: {w1_step}"
    print(f"Chain: prediction {y_hat:g}, loss {loss:g}, slopes ({dw1:g}, {dw2:g}); "
          f"one step moves w1 to {w1_step:.1f}, prediction {y_step:.1f}, loss {loss_step:.2f}")

    # No single sign test answers "exactly two apart", but two clipped units do.
    for c, f in examples:
        x = f - c
        assert (relu(x - 1) + relu(-x - 1) == 1) == (abs(x) == 2), f"ReLU pair at {(c, f)}"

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
