# SPDX-License-Identifier: MIT
"""Lab 10. A one-cell LSTM holds a pulse with fixed, programmable gates.

Try: Raise the flag threshold from 0.01 to 0.1. Which headers can you read?
"""

import numpy as np


def run(pulse, f, steps=100, close=False, feedback=False):
    c = 0.5 * np.tanh(pulse)
    h = 0.5 * np.tanh(c)
    for t in range(steps):
        if feedback:
            f = 1 / (1 + np.exp(-(np.log(99) + 2 * h)))
        c = f * c  # candidate is tanh(0), input gate still 0.5
        o = 1e-6 if close and t < steps - 1 else 0.5
        h = o * np.tanh(c)
        if close and t == 49:
            assert abs(h) < 1e-6
            if not feedback and f == 0.99:
                assert c > 0.1  # Hidden from the output, still stored.
    return h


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
        assert np.isclose(slope, fd, atol=1e-10, rtol=1e-7)
        # With no feedback, the hidden output cannot change the next gate.
        assert run(a, f, close=True) == run(a, f)
        if f == 0.99:
            assert np.isclose(fd, 0.03225, atol=5e-6)
        if f == 0.90:
            assert np.isclose(fd, 0.00000239, atol=5e-9)

        if f == 0.999:
            assert np.isclose(fd, 0.07163, atol=5e-6)

    # Use a read threshold so tiny residuals cannot count as usable memory.
    for keep in (0.90, 0.99):
        output = np.array([run(a, keep), run(-a, keep)])
        flags = np.where(np.abs(output) > 0.01, np.sign(output), 0).astype(int)
        assert np.array_equal(np.sign(output), [1, -1])
        assert np.array_equal(flags, [1, -1] if keep == 0.99 else [0, 0])
        print(f"Keep {keep}, Celsius and Fahrenheit flags", flags)
    opened = run(a, 0.99, feedback=True)
    closed = run(a, 0.99, close=True, feedback=True)
    print(f"With feedback, open {opened:.5f}, closed then reopened {closed:.5f}")
    assert opened > closed and np.allclose(
        [opened, closed], [0.09201, 0.07292], atol=5e-6
    )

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
