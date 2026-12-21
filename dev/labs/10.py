# SPDX-License-Identifier: MIT
"""Lab 10. A one-cell LSTM holds a pulse with fixed, programmable gates.

Try: Raise the flag threshold from 0.01 to 0.1. Which headers can you read?
"""

import numpy as np


def run(pulse, f, steps=100, close=False, feedback=False, retentions=None):
    c = 0.5 * np.tanh(pulse)
    h = 0.5 * np.tanh(c)
    for t in range(steps):
        if feedback:
            f = 1 / (1 + np.exp(-(np.log(99) + 2 * h)))
        if retentions is not None:
            retentions.append(f)
        c = f * c  # candidate is tanh(0), input gate still 0.5
        o = 1e-6 if close and t < steps - 1 else 0.5
        h = o * np.tanh(c)
        if close and t == 49:
            if feedback:
                assert abs(c) > 0.1, f"lost the pulse at step {t + 1}: {c}"
            else:
                # Hidden from the output, still stored.
                expected = 0.5 * np.tanh(pulse) * f ** (t + 1)
                assert np.isclose(c, expected, rtol=1e-10, atol=1e-12), f"stored {c} at step {t + 1}"
    return h


def compare_feedback(pulse):
    open_rates, closed_rates = [], []
    opened = run(pulse, 0.99, feedback=True, retentions=open_rates)
    closed = run(pulse, 0.99, close=True, feedback=True, retentions=closed_rates)
    # The first step sees the same exposed pulse in both runs.
    assert open_rates[0] == closed_rates[0]
    # Hiding the output weakens the boost for Celsius and the drop for Fahrenheit.
    for step, (f_open, f_closed) in enumerate(zip(open_rates[1:], closed_rates[1:]), 2):
        if pulse > 0:
            assert 0.99 < f_closed < f_open, f"{step=}, {f_open=}, {f_closed=}"
        else:
            assert f_open < f_closed < 0.99, f"{step=}, {f_open=}, {f_closed=}"
        assert abs(f_closed - 0.99) < 1e-6, f"{step=}, {f_closed=}"
    return opened, closed


if __name__ == "__main__":
    a = np.arctanh(0.8)
    for f in (0.90, 0.99, 0.999):
        # The pulse stores 0.5 * 0.8 = 0.4 before 100 retention steps.
        slope = 0.5 * (1 - np.tanh(0.4 * f**100) ** 2) * f**100 * 0.5 * (1 - 0.8**2)
        eps = 1e-5
        fd = (run(a + eps, f) - run(a - eps, f)) / (2 * eps)
        print(
            f"Keep {f}, cell ratio {f**100:.5g}, output {run(a, f):.5g}, slope {fd:.5g}"
        )
        assert np.isclose(slope, fd, atol=1e-10, rtol=1e-7), f"{slope=}"
        # With no feedback, the hidden output cannot change the next gate.
        reopened, always_open = run(a, f, close=True), run(a, f)
        assert reopened == always_open, f"{f=}, {reopened=}, {always_open=}"
        if f == 0.99:
            assert np.isclose(fd, 0.03225, atol=5e-6), f"{fd=}"
        if f == 0.90:
            assert np.isclose(fd, 0.00000239, atol=5e-9), f"{fd=}"

        if f == 0.999:
            assert np.isclose(fd, 0.07163, atol=5e-6), f"{fd=}"

    # Use a read threshold so tiny residuals cannot count as usable memory.
    threshold = 0.01
    observed = []
    for keep in (0.90, 0.99):
        output = np.array([run(a, keep), run(-a, keep)])
        flags = np.where(np.abs(output) > threshold, np.sign(output), 0).astype(int)
        assert np.array_equal(np.sign(output), [1, -1]), f"{np.sign(output)=}"
        print(f"Keep {keep}, Celsius and Fahrenheit flags", flags)
        observed.append(flags)
    if threshold == 0.01:
        assert np.array_equal(observed, [[0, 0], [1, -1]]), f"flags at threshold {threshold}: {observed}"
    elif threshold == 0.1:
        assert not np.any(observed), f"flags at threshold {threshold}: {observed}"
    opened, closed = compare_feedback(a)
    print(f"Celsius with feedback, open {opened:.5f}, closed then reopened {closed:.5f}")
    assert opened > closed, f"{opened=}"
    assert np.allclose(
        [opened, closed], [0.09201, 0.07292], atol=5e-6
    ), f"{[opened, closed]=}"
    if threshold == 0.01:
        assert closed > threshold, f"{closed=}"
    opened, closed = compare_feedback(-a)
    print(f"Fahrenheit with feedback, open {opened:.5f}, closed then reopened {closed:.5f}")
    assert np.allclose([opened, closed], [-0.05692, -0.07236], atol=5e-6), f"{[opened, closed]=}"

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
