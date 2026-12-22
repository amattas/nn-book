# SPDX-License-Identifier: MIT
"""Lab 24. Can a rank-one correction restore the route for a lost bag?

Try: Set RANK to 16. Does the large layer's share of the original space move
by more or less than one percentage point?
"""
import numpy as np

RANK = 8

# Rows are desks (train, bus, ferry). Columns count coach, platform, dock.
W = np.array([[0.49, 1.0, 0.0], [0.51, 0.0, 0.0], [0.0, 0.0, 1.0]])
x = np.array([1.0, 0.0, 0.0])
step = 0.25


def quantize(matrix):
    return np.clip(np.rint(matrix / step), -8, 7).astype(np.int8)


q = quantize(np.array([3.0, -3.0]))
assert q.tolist() == [7, -8], f"{q=}"
assert np.isclose(3 - q[0] * step, 1.25), f"{q=}"
codes = quantize(W)
base = codes * step  # Emulate four-bit values, without packing them.
assert np.allclose(W @ x, [0.49, 0.51, 0.0]), f"{W=}, {x=}"
assert np.allclose(base @ x, [0.5, 0.5, 0.0]), f"{base=}, {x=}"
assert np.argmax(W @ x) == 1, f"{W=}, {x=}"
assert np.argmax(base @ x) == 0, f"{base=}, {x=}"
print("Coach scores:", W @ x, "rounded:", base @ x)

# A separate two-desk sorter: with two words per score, rounding errors add up to a reversal.
pair = np.array([[0.38, 0.38], [0.61, 0.16]])  # train and bus weights, two words
both = np.ones(2)
assert (pair @ both)[1] > (pair @ both)[0], f"{pair=}"
assert np.allclose(quantize(pair) * step @ both, [1.0, 0.75]), f"{pair=}"
print("Separate two-desk sorter:", pair @ both, "rounded:", quantize(pair) * step @ both)

# Pruning: drop weights below 0.50, which removes only the train desk's 0.49 for coach.
counts = np.array([2.0, 1.0, 0.0])  # coach, coach, platform
pruned = np.where(np.abs(W) < 0.5, 0.0, W)
assert np.count_nonzero(pruned != W) == 1, f"{pruned=}"
assert np.allclose(W @ counts, [1.98, 1.02, 0.0]) and np.argmax(W @ counts) == 0, f"{W=}"
assert np.allclose(pruned @ counts, [1.0, 1.02, 0.0]) and np.argmax(pruned @ counts) == 1
# OBD on one squared-error desk: word 0 appears twice in every message, word 1 once in four.
msgs = np.array([[2.0, 1.0], [2.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
fit = np.linalg.lstsq(msgs, msgs @ np.array([0.49, 0.6]), rcond=None)[0]
assert np.allclose(fit, [0.49, 0.6]), f"{fit=}"
def loss(w):
    return 0.5 * np.mean((msgs @ w - msgs @ fit) ** 2)


saliency = 0.5 * np.mean(msgs**2, axis=0) * fit**2  # (1/2) E[x_k^2] w_k^2
actual = [loss(np.where(np.arange(2) == k, 0.0, fit)) - loss(fit) for k in range(2)]
assert np.allclose(actual, saliency), f"{actual=}, {saliency=}"
assert round(saliency[0], 2) == 0.48 and np.isclose(saliency[1], 0.045), f"{saliency=}"
print("Coach, coach, platform:", W @ counts, "pruned:", pruned @ counts)


# Distillation: an invented teacher and the nine-weight student, scores for one coach.
def softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()


teacher = np.array([0.45, 0.54, 0.01])
ut, z = np.log(teacher), W @ x
soft = {t: softmax(ut / t) for t in (1, 2, 4, 8)}
assert np.allclose(soft[1], teacher), f"{soft=}"
assert np.allclose(soft[2], [0.446, 0.488, 0.066], atol=5e-4), f"{soft=}"
assert np.allclose(soft[4], [0.411, 0.430, 0.159], atol=5e-4), f"{soft=}"
assert np.allclose(soft[8], [0.378, 0.387, 0.235], atol=5e-4), f"{soft=}"
assert np.allclose(softmax(z / 8), [0.340, 0.341, 0.320], atol=5e-4), f"{z=}"
sure = np.log([0.45, 0.5499, 0.0001])  # a more confident teacher
gap1, gap4 = soft[1][2] - softmax(sure)[2], soft[4][2] - softmax(sure / 4)[2]
assert np.isclose(gap1, 0.0099) and round(softmax(sure / 4)[2], 3) == 0.056, f"{gap1=}"
assert round(gap4 / gap1) == 10, f"{gap1=}, {gap4=}"
grad = softmax(z) - teacher  # tau = 1
z1 = z - grad  # one step, step size one
p1 = softmax(z1)
assert np.allclose(grad, [-0.070, -0.153, 0.223], atol=5e-4), f"{grad=}"
assert np.allclose(z1, [0.560, 0.663, -0.223], atol=5e-4), f"{z1=}"
assert np.allclose(p1, [0.390, 0.432, 0.178], atol=5e-4), f"{p1=}"
lead0, lead1 = softmax(z)[1] - softmax(z)[0], p1[1] - p1[0]
assert lead0 < 0.01 and round(lead1, 2) == 0.04, f"{lead0=}, {lead1=}"
z100 = z.copy()
for _ in range(100):
    z100 -= softmax(z100) - teacher
assert np.allclose(np.round(softmax(z100), 2), teacher), f"{z100=}"
for t, exact, approx in ((8, 0.0106, 0.0118), (4, 0.0369, 0.0472)):
    g = (softmax(z / t) - softmax(ut / t)) / t
    zc, uc = z - z.mean(), ut - ut.mean()
    a = (zc - uc) / (3 * t**2)
    assert round(g[2], 4) == exact and round(a[2], 4) == approx, f"{t=}, {g=}, {a=}"
print("Teacher at tau 8:", np.round(soft[8], 3), "student after one distillation step:", np.round(p1, 3))

# Fit the original scores on this one example by squared error.
A = np.array([[1.0, 0.0, 0.0]])
B = np.zeros((3, 1))


def grads(A, B):
    error = base @ x + B @ (A @ x) - W @ x
    return np.outer(error, A @ x), np.outer(B.T @ error, x)


dB0, dA0 = grads(np.zeros_like(A), np.zeros_like(B))
assert not dB0.any(), f"{dB0=}"
assert not dA0.any(), f"{dA0=}"
dB, dA = grads(A, B)
assert np.allclose(dB[:, 0], [0.01, -0.01, 0.0]), f"{dB=}"
assert not dA.any(), f"{dA=}"
B -= dB
A -= dA
corrected = base + B @ A
assert A.size + B.size == 6, f"{A=}, {B=}"
assert W.size == 9, f"{W=}"
assert np.allclose(corrected, W), f"{corrected=}, {W=}"
assert np.argmax(corrected @ x) == 1, f"{corrected=}, {x=}"
print("After one step:", corrected @ x)

# A port town keeps its own column over the same frozen codes.
B_port = np.array([[0.0], [0.0], [0.75]])
port = base @ x + B_port @ (A @ x)
assert np.allclose(port, [0.5, 0.5, 0.75]), f"{port=}"
assert np.argmax(port) == 2, f"{port=}"
print("Port town coach scores:", port)

# A second independent rounding error survives the same training example.
target = W.copy()
target[2, 2] = 0.94
assert np.allclose(quantize(target) * step, base), f"{base=}, {step=}"
assert np.allclose(target @ x, corrected @ x), f"{target=}, {x=}"
assert np.linalg.matrix_rank(target - base) == 2, f"{target=}, {base=}"
dock = np.array([0.0, 0.0, 1.0])
gap = (corrected @ dock - target @ dock)[2]
assert np.isclose(gap, 0.06), f"{gap=}"
print(f"Remaining dock error: {gap:.2f}")

# Keep only the largest singular direction, this time fitting all columns.
delta = target - base
u, s, vt = np.linalg.svd(delta)
best = s[0] * np.outer(u[:, 0], vt[0])
residual = np.linalg.norm(delta - best)  # Frobenius norm
assert np.allclose(best @ dock, delta @ dock), f"{best=}, {dock=}"
assert np.allclose(best @ x, 0), f"{best=}, {x=}"
assert np.argmax((base + best) @ x) == 0, f"{best=}, {x=}"  # The tie is back.
assert np.isclose(residual, np.sqrt(2) * 0.01), f"{residual=}"
print(f"Best rank-one residual {residual:.5f}")

# NF4 values from Dettmers et al. (2023), Appendix E.
NF4 = np.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ]
)
scale = np.abs(W).max()  # One block holds all nine weights.
nf4 = np.abs(W[..., None] / scale - NF4).argmin(axis=-1)
decoded = NF4[nf4] * scale
assert scale == 1.0, f"{scale=}"
assert nf4[0, 0] == 12 and nf4[1, 0] == 13, f"{nf4=}"
assert np.allclose(decoded @ x, [0.4407, 0.5626, 0.0], atol=1e-4), f"{decoded=}"
assert np.argmax(decoded @ x) == 1, f"{decoded=}"
print("NF4 coach scores:", np.round(decoded @ x, 4))


def storage(m, n, block=64, r=1, show=True):
    weights = m * n
    packed = (weights + 1) // 2
    steps = 2 * ((weights + block - 1) // block)
    adapter = 2 * r * (m + n)
    total = packed + steps + adapter
    if show:
        print(
            f"{m} by {n} bytes: unpacked codes {weights}, packed {packed}, "
            f"steps {steps}, adapter {adapter}, total {total}, dense {2*weights}"
        )
    return total, 2 * weights, adapter


small = storage(3, 3)
assert small == (19, 18, 12), f"Small layer bytes: {small}"
towns = {t: (small[0] - small[2] + small[2] * t, small[1] * t) for t in (1, 2)}
assert towns == {1: (19, 18), 2: (31, 36)}, f"{towns=}"  # shared base, per-town adapters
total, dense, adapter = storage(4096, 4096, r=RANK)
share = {r: storage(4096, 4096, r=r, show=False)[0] / dense for r in (8, 16)}
assert round(share[8], 3) == 0.270 and round(share[16], 3) == 0.273, f"{share=}"
assert share[16] - share[8] < 0.01, f"{share=}"  # Less than one percentage point.
if RANK == 16:
    assert adapter == 262_144, f"{adapter=}"


def qlora_training_bytes(m, n, r, block=64, block2=256):
    """Bytes for one frozen NF4 layer and its adapter during training."""
    weights = m * n
    blocks = weights // block
    parts = {
        "NF4 codes": weights // 2,
        "scales (8-bit, double quantized)": blocks + 4 * (blocks // block2),
        "adapter weights (16-bit)": 2 * r * (m + n),
        "adapter gradients (16-bit)": 2 * r * (m + n),
        "Adam averages (2 x 32-bit)": 8 * r * (m + n),
    }
    full = 2 * weights + 2 * weights + 8 * weights  # 16-bit weights and grads, Adam
    for name, size in parts.items():
        print(f"  {name}: {size:,}")
    print(f"  total {sum(parts.values()):,} against full fine-tuning {full:,}")
    return parts, full


parts, full = qlora_training_bytes(4096, 4096, r=8)
assert parts["NF4 codes"] == 8_388_608, f"{parts=}"
assert parts["scales (8-bit, double quantized)"] == 266_240, f"{parts=}"
assert sum(list(parts.values())[2:]) == 786_432, f"{parts=}"
assert sum(parts.values()) == 9_441_280 and full == 201_326_592, f"{parts=}"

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
