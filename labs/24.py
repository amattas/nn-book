# SPDX-License-Identifier: MIT
"""Lab 24. Can a rank-one correction restore the route for a lost bag?

Try: Set RANK to 16. What happens to adapter storage for the large layer?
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


def storage(m, n, block=64, r=1):
    weights = m * n
    packed = (weights + 1) // 2
    steps = 2 * ((weights + block - 1) // block)
    adapter = 2 * r * (m + n)
    total = packed + steps + adapter
    print(
        f"{m} by {n} bytes: unpacked codes {weights}, packed {packed}, "
        f"steps {steps}, adapter {adapter}, total {total}, dense {2*weights}"
    )
    return total, 2 * weights, adapter


small = storage(3, 3)
assert small == (19, 18, 12), f"Small layer bytes: {small}"
total, dense, adapter = storage(4096, 4096, r=RANK)
if RANK == 8:
    assert round(total / dense, 3) == 0.270, f"{total=}, {dense=}"
if RANK == 16:
    assert adapter == 262_144 and round(total / dense, 3) == 0.273, f"{total=}"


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
