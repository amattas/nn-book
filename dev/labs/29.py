# SPDX-License-Identifier: MIT
"""Lab 29. Exact writes, cross-talk, decay and a filter gradient.

Try: Set KEEP to 1. What happens to the perpendicular and overlapping reads?
"""
import numpy as np

KEEP = 0.9


def write(S, k, v, beta=1.0, alpha=1.0):
    base = alpha * S
    return base + beta * np.outer(v - base @ k, k)


# The chapter's worked numbers outside the memory itself.
mixture = 0.8 * 0.9 + 0.2 * 0.1
cache_gib = 2 * 32 * 32768 * 8 * 128 * 2 / 2**30
state_mib = 32 * 8 * 128 * 128 * 2 / 2**20
print(f"mixture {mixture:.2f}, cache {cache_gib:.0f} GiB, state {state_mib:.0f} MiB")
assert np.isclose(mixture, 0.74) and cache_gib == 4 and state_mib == 8
attention_cost, delta_cost = 32768 * (128 + 128), 3 * 128 * 128
ratio = attention_cost / delta_cost
print(f"per-token multiply-adds {attention_cost} {delta_cost}, ratio {ratio:.0f}")
assert (attention_cost, delta_cost, round(ratio)) == (8388608, 49152, 171)

leak = np.log(2)
for step, kept, added, after_ten in [
    (0.01, 0.993, 0.010, 1.87),
    (0.1, 0.933, 0.097, 1.0),
    (1.0, 0.5, 0.721, 0.002),
    (3.0, 0.125, 1.262, 0.0),
]:
    A = np.exp(-leak * step)
    B = (1 - A) / leak
    print(
        f"time step {step}: keeps {A:.3f}, adds {B:.3f}u, ten quiet steps leave {2*A**10:.3f}"
    )
    assert np.allclose(
        [A, B, 2 * A**10], [kept, added, after_ten], atol=5e-3
    ), f"{step=}"
A3 = np.exp(-3 * leak)
# Read the setting as leak * level, so a steady input reads as itself.
level = A3 * (2 / leak) + (1 - A3) / leak * 5
reading = leak * level
print(f"long step from setting 2 toward input 5 reads {reading:.3f}, resting level {5/leak:.2f}")
assert np.allclose([reading, 5 / leak], [4.625, 7.21], atol=5e-3)
assert np.isclose(reading, 0.125 * 2 + 0.875 * 5)

a = np.array([1.0, 0.0])
S = write(np.zeros((1, 2)), a, np.array([2.0]))
assert np.allclose(S @ a, 2), f"{S=}"
for cosine in [-0.6, 0.0, 0.6, 1.0]:
    b = np.array([cosine, np.sqrt(1 - cosine**2)])
    before = (S @ b).item()
    error = 5 - before
    new = write(S, b, np.array([5.0]))
    first, second = (new @ a).item(), (new @ b).item()
    print(
        f"cosine {cosine}: fan 2 read {before:.2f}, error {error:.2f};"
        f" after the write fan 1 reads {first:.2f}, fan 2 reads {second:.2f}"
    )
    assert np.isclose(second, 5), f"{new=}, {b=}"
    assert np.isclose(first, 2 + error * cosine), f"{new=}, {cosine=}"
    if cosine == -0.6:
        assert np.allclose([before, error, first], [-1.2, 6.2, -1.72]), f"{new=}"
    if cosine == 0.6:
        assert np.allclose([before, error, error * cosine], [1.2, 3.8, 2.28])
        loss = (before - 5) ** 2 / 2
        gradient = (S @ b - 5) * b
        print(f"loss {loss:.2f}, gradient {gradient[0]}")
        assert np.isclose(loss, 7.22) and np.allclose(S - gradient, new)

perpendicular = np.array([0.0, 1.0])
faded = write(S, perpendicular, np.array([5.0]), alpha=KEEP)
print("perpendicular key with forgetting", faded[0])
assert np.allclose(faded, [[2 * KEEP, 5.0]]), f"{faded=}"
b = np.array([0.6, 0.8])
gated = write(S, b, np.array([5.0]), alpha=KEEP)
print("overlapping key with forgetting", gated[0])
assert np.allclose(gated @ b, 5), f"{gated=}"
if KEEP == 0.9:
    assert np.allclose(faded, [[1.8, 5.0]]), f"{faded=}"
    assert np.allclose(gated, [[4.152, 3.136]]), f"{gated=}"

long_key = 2 * b
unit = long_key / np.linalg.norm(long_key)
read = write(S, unit, np.array([5.0])) @ unit
print("normalized key read", read)
assert np.allclose(read, 5), f"{read=}"
for rate, expected in [(1.0, 12.8), (0.25, 5.0)]:
    updated = write(S, long_key, np.array([5.0]), beta=rate)
    assert np.allclose(updated @ long_key, expected), f"{updated=}, {long_key=}"
    print("norm two, write strength", rate, "read", updated @ long_key)


def filter_end(x):
    h = 0.0
    for u in x:
        h = 0.5 * h + u
    return h


x = np.arange(4.0)
e = np.array([1.0, 0.0, 0.0, 0.0])
change = filter_end(x + e) - filter_end(x)
print(f"unit change {change:.6f}")
assert np.isclose(change, 0.5**3), f"{change=}"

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
