# SPDX-License-Identifier: MIT
"""Lab 13. Trace signal and gradient power through identically seeded ReLU stacks.

A last experiment widens one random ReLU layer past the number of training
rows and scores the smallest exact fit on fresh rows.

Try: Set BRANCH_GAIN to 2, full He scale inside every pre-activation branch.
Each block now adds a correction about as strong as its input. How large does
the forward ratio grow over twenty blocks?
"""

import numpy as np

GAIN = 1  # weight variance GAIN / d in the post-activation runs
BRANCH_GAIN = 0.1  # weight variance BRANCH_GAIN / d in the pre-activation branch


def trace(
    gain, residual=False, depth=20, width=64, seed=123, order="post", return_masks=False
):
    """Return (forward ratio, backward ratio) for one seeded stack.

    order="post": each layer computes ReLU(W x). With residual=True this is a
    branch that ends in a rectifier, so every correction is nonnegative
    (real ResNets avoid this).
    order="pre": each branch computes W ReLU(x), so it ends in a weight layer
    and its corrections have mean zero (the pre-activation order).
    """
    rng = np.random.default_rng(seed)
    # Rows are examples. W is output by input, so a batch is x @ W.T.
    x = rng.normal(size=(32, width))
    start_power = np.mean(x**2)
    tape = []
    for _ in range(depth):
        w = rng.normal(size=(width, width)) * np.sqrt(gain / width)
        if order == "post":
            z = x @ w.T
            tape.append((w, z > 0))
            correction = np.maximum(z, 0)
        else:
            tape.append((w, x > 0))
            correction = np.maximum(x, 0) @ w.T
        x = correction + (x if residual else 0)
    # Slopes of a fixed random linear readout of the final scores.
    g = rng.normal(size=x.shape)
    output_grad_power = np.mean(g**2)
    for w, active in reversed(tape):
        if order == "post":
            branch = (g * active) @ w
        else:
            branch = (g @ w) * active
        g = branch + (g if residual else 0)
    input_grad_power = np.mean(g**2)
    # Forward: power at the output over power at the input.
    # Backward: gradient power at the input over gradient power at the output.
    ratios = np.mean(x**2) / start_power, input_grad_power / output_grad_power
    if return_masks:
        return ratios, [mask for _, mask in tape]
    return ratios


def mean_share(gain, depth=20, width=64, seed=123):
    """Share of the final stream's power held by its squared feature means.

    Uses the same forward draws as trace(gain, True) with order="post".
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(32, width))
    for _ in range(depth):
        w = rng.normal(size=(width, width)) * np.sqrt(gain / width)
        x = np.maximum(x @ w.T, 0) + x
    return np.mean(x.mean(axis=0) ** 2) / np.mean(x**2)


def weight_grad_rms(gain, depth=20, width=64, seed=123):
    """Return the RMS weight gradient of each layer in a plain ReLU(W x) stack.

    Uses the same random draws as trace(gain). Layer k's weight gradient is
    its masked backward signal times its input: (g * active).T @ x_in.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(32, width))
    tape = []
    for _ in range(depth):
        w = rng.normal(size=(width, width)) * np.sqrt(gain / width)
        z = x @ w.T
        tape.append((w, z > 0, x))
        x = np.maximum(z, 0)
    g = rng.normal(size=x.shape)
    rms = []
    for w, active, x_in in reversed(tape):
        gz = g * active
        rms.append(np.sqrt(np.mean((gz.T @ x_in) ** 2)))
        g = gz @ w
    return np.array(rms[::-1])


def draw_task(seed, noise=0.3, units=1000, rows=40, inputs=10):
    """Return (rng, v, (x, y), (x_fresh, y_fresh)) for one random task.

    v holds the frozen first-layer weights. Targets follow a random linear rule
    plus noise. Every experiment below reuses these draws.
    """
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(units, inputs)) * np.sqrt(2 / inputs)
    rule = rng.normal(size=inputs) / np.sqrt(inputs)

    def draw(count):
        x = rng.normal(size=(count, inputs))
        return x, x @ rule + noise * rng.normal(size=count)

    return rng, v, draw(rows), draw(500)


def baselines(seeds=200):
    """Fresh MSE of predicting zero and of least squares on the raw inputs."""
    results = np.empty((seeds, 2))
    for seed in range(seeds):
        _, _, (x, y), (x_fresh, y_fresh) = draw_task(seed)
        w = np.linalg.lstsq(x, y, rcond=None)[0]
        results[seed] = np.mean(y_fresh**2), np.mean((x_fresh @ w - y_fresh) ** 2)
    return results


def smallest_eigenvalues(widths, seeds=200):
    """Smallest eigenvalue of Phi Phi^T per draw, for widths >= the row count."""
    results = np.empty((seeds, len(widths)))
    for seed in range(seeds):
        _, v, (x, _), _ = draw_task(seed)
        phi = np.maximum(x @ v.T, 0)
        for i, width in enumerate(widths):
            # Squared singular values of Phi are the eigenvalues of Phi Phi^T.
            results[seed, i] = np.linalg.svd(phi[:, :width], compute_uv=False)[-1] ** 2
    return results


def width_sweep(widths, shuffle=False, penalty=0.1, noise=0.3, seeds=200):
    """Fit the output weights of ReLU(V x), with V random and frozen.

    Targets follow a random linear rule plus noise with standard deviation noise.
    Returns an array of shape (seeds, widths, 4). The last axis holds training
    MSE, MSE on 500 fresh rows, the length of the output weights and the fresh
    MSE with an L2 penalty. Each width reuses the first units of the same
    layer, so a wider layer can copy a narrower fit. With shuffle=True the
    training targets are permuted, which breaks their link to the inputs.
    """
    results = np.empty((seeds, len(widths), 4))
    for seed in range(seeds):
        rng, v, (x, y), (x_fresh, y_fresh) = draw_task(seed, noise)
        train, fresh = np.maximum(x @ v.T, 0), np.maximum(x_fresh @ v.T, 0)
        rows = len(y)
        if shuffle:
            y = rng.permutation(y)
        for i, width in enumerate(widths):
            f, g = train[:, :width], fresh[:, :width]
            # lstsq returns the shortest weight vector among all best fits.
            w = np.linalg.lstsq(f, y, rcond=None)[0]
            # Chapter 2's penalty on every weight, solved with a rows-by-rows matrix.
            gram = f @ f.T / rows + penalty * np.eye(rows)
            w_penalty = f.T @ np.linalg.solve(gram, y / rows)
            results[seed, i] = (
                np.mean((f @ w - y) ** 2),
                np.mean((g @ w - y_fresh) ** 2),
                np.linalg.norm(w),
                np.mean((g @ w_penalty - y_fresh) ** 2),
            )
    return results


if __name__ == "__main__":
    a, masks1 = trace(1, return_masks=True)
    b, masks2 = trace(2, return_masks=True)
    for layer, (x, y) in enumerate(zip(masks1, masks2), start=1):
        assert np.array_equal(
            x, y
        ), f"Layer {layer}: {np.count_nonzero(x != y)} mask changes"
    print("plain stacks: forward and backward power ratios")
    print("gain 1", *(f"{value:.6g}" for value in a))
    print("gain 2", *(f"{value:.6g}" for value in b))
    assert np.allclose(np.array(a) * 2**20, b), (a, b)
    assert np.allclose(a, [1.287e-6, 5.731e-7], rtol=0.001, atol=0), a
    assert np.allclose(b, [1.3494, 0.6009], rtol=0.001), b
    gain4 = trace(4)
    assert np.allclose(gain4, np.array(b) * 2**20), f"{gain4=}, gain 2: {b}"
    runs = np.array([trace(2, seed=i) for i in range(20)])
    print("gain 2 range over seeds 0-19", runs.min(0).round(2), runs.max(0).round(2))
    assert np.allclose(runs.min(0), [0.11, 0.25], atol=0.005), runs.min(0)
    assert np.allclose(runs.max(0), [1.87, 1.50], atol=0.005), runs.max(0)

    # Weight gradients: backward signal times layer input, layer by layer.
    wg1, wg2 = weight_grad_rms(1), weight_grad_rms(2)
    print("weight-gradient RMS, last layer over first, gain 1 and gain 2",
          f"{wg1[-1] / wg1[0]:.3g}", f"{wg2[-1] / wg2[0]:.3g}")
    print("weight-gradient RMS, gain 2 over gain 1, every layer",
          f"{(wg2 / wg1).min():.3g}", f"{(wg2 / wg1).max():.3g}")
    # The input gradient shrinks about 1,300-fold in size, the weight gradients do not.
    assert np.isclose(wg1[-1] / wg1[0], 1.55, atol=0.005), wg1
    assert np.isclose(wg2[-1] / wg2[0], 1.55, atol=0.005), wg2
    # Every layer's weight gradient is 2**9.5, about 724, times smaller at gain 1.
    assert np.allclose(wg2 / wg1, 2**9.5, rtol=1e-6), wg2 / wg1

    print("residual stacks")
    zero_branch = trace(0, True)
    print("zero branch", *zero_branch)
    assert zero_branch == (1.0, 1.0), f"{zero_branch=}"

    # Branches that end in a rectifier add only nonnegative corrections.
    post = trace(GAIN, True)
    print(f"post-activation branch, gain {GAIN}", *(f"{value:.3g}" for value in post))
    if GAIN == 1:
        assert post[0] > 1e6, post
        assert np.allclose(post, [2.554e6, 1.029e5], rtol=0.001), post
        assert 1.9 < post[0] ** (1 / 20) < 2.3, post
        assert 1.7 < post[1] ** (1 / 20) < 1.9, post
    small_post = trace(0.1, True)
    print("post-activation branch, gain 0.1", *(f"{value:.3g}" for value in small_post))
    assert np.allclose(small_post, [51.0, 4.23], rtol=0.002), small_post
    # Nonnegative corrections build a shared positive mean in every feature.
    shares = mean_share(1), mean_share(0.1)
    print("squared-mean share of power after 20 blocks, gain 1 and gain 0.1",
          *(f"{value:.3g}" for value in shares))
    assert min(shares) > 0.9, shares

    # Branches that end in a weight layer add corrections with mean zero.
    pre = trace(BRANCH_GAIN, True, order="pre")
    print(
        f"pre-activation branch, gain {BRANCH_GAIN}", *(f"{value:.3g}" for value in pre)
    )
    if BRANCH_GAIN == 0.1:
        # Each block adds about 1/20 of the power: (1 + 1/20)**20 is about 2.65.
        assert np.allclose(pre, [2.77, 2.88], atol=0.005), pre
        pre_runs = np.array([trace(0.1, True, seed=i, order="pre") for i in range(20)])
        print(
            "pre-activation range over seeds 0-19",
            pre_runs.min(0).round(2),
            pre_runs.max(0).round(2),
        )
        assert np.allclose(pre_runs.min(0), [2.15, 2.18], atol=0.005), pre_runs
        assert np.allclose(pre_runs.max(0), [2.98, 3.06], atol=0.005), pre_runs
    # The Try it answer: printed above only when BRANCH_GAIN is 2.
    full_pre = trace(2, True, order="pre")
    assert np.allclose(full_pre, [7.83e5, 1.034e6], rtol=0.002), full_pre
    assert 1.9 < full_pre[0] ** (1 / 20) < 2.0, full_pre

    print("more weights than rows")
    # One equation, w1 + 2 w2 = 5. A step of 0.2 solves it from either start.
    row, target = np.array([1.0, 2.0]), 5.0
    fits = [w - 0.2 * (row @ w - target) * row for w in np.array([[0.0, 0], [4, -2]])]
    print("one step from (0, 0) and (4, -2)", *(w.round(6) for w in fits))
    assert np.allclose(fits, [[1, 2], [5, 0]]), fits
    assert np.allclose(np.linalg.pinv(row[None]) @ [target], fits[0]), fits[0]

    # Medians over 200 draws. Near 40 weights a few runs are enormous.
    widths = [5, 15, 40, 100, 1000]
    sweep = width_sweep(widths)
    medians = np.median(sweep, axis=0)
    print("weights, training MSE, fresh MSE, weight length, fresh MSE with penalty")
    for width, values in zip(widths, medians):
        print(f"{width:5d}", *(f"{value:.2f}" for value in values))
    small, dip, peak, past, wide = medians[:, 1]
    assert dip < small < peak and peak > 10 * dip, medians
    assert wide < past < dip, medians
    # The chapter's table, to its two printed decimals.
    table = [
        [0.64, 0.83, 0.85, 0.80],
        [0.20, 0.55, 1.50, 0.47],
        [0, 14.94, 11.64, 0.27],
        [0, 0.35, 0.97, 0.20],
        [0, 0.22, 0.23, 0.21],
    ]
    assert np.allclose(medians, table, rtol=0, atol=0.0051), medians
    assert np.sum(sweep[:, 2, 1] > 1000) == 11, "count of enormous runs at 40"
    assert np.all(sweep[:, 2:, 0] < 1e-12), sweep[:, 2:, 0].max()
    # A wider layer can copy the narrower fit, so its shortest fit is no longer.
    assert np.all(np.diff(sweep[:, 2:, 2]) < 0), medians
    # More units also mean more features per prediction, so compare length * sqrt(width).
    scaled = sweep[:, 2:, 2] * np.sqrt(widths[2:])
    assert np.all(np.diff(scaled) < 0), "scaled length rose with width"
    assert np.allclose(np.median(scaled, axis=0), [73.6, 9.7, 7.4], atol=0.05), scaled
    # With an L2 penalty the peak at 40 is gone.
    assert medians[2, 3] < medians[1, 3] < medians[0, 3], medians
    assert np.all(sweep[:, 4, 3] < sweep[:, 4, 1]), "penalty lost a run at 1000"
    shuffled = np.median(width_sweep([1000], shuffle=True), axis=0)[0]
    print(
        "shuffled targets, 1000 weights: training and fresh MSE",
        *(f"{value:.2f}" for value in shuffled[:2]),
    )
    assert shuffled[0] < 1e-12 and 10.5 < shuffled[1] / wide < 11.5, shuffled
    assert np.isclose(shuffled[1], 2.47, rtol=0, atol=0.0051), shuffled

    # Two yardsticks for the table: no features at all, and the ten raw inputs.
    zero_mse, linear_mse = np.median(baselines(), axis=0)
    print("fresh MSE, predicting zero and least squares on the ten inputs",
          f"{zero_mse:.2f} {linear_mse:.2f}")
    assert np.allclose([zero_mse, linear_mse], [1.01, 0.12], rtol=0, atol=0.0051)
    assert linear_mse < medians[:, [1, 3]].min(), "a width beat the ten inputs"
    assert shuffled[1] > zero_mse, (shuffled, zero_mse)

    # Why 40 is special: the smallest eigenvalue of the rows-by-rows matrix.
    lowest = np.median(smallest_eigenvalues(widths[2:]), axis=0)
    print("smallest eigenvalue of Phi Phi^T at 40, 100 and 1000 weights",
          *(f"{value:.2g}" for value in lowest))
    assert np.allclose(lowest, [0.00076, 0.76, 17], rtol=0.02), lowest
    # Noise alone does not make the peak. Exact targets leave a smaller one.
    clean = np.median(width_sweep(widths, noise=0), axis=0)[1:3, 1]
    print("fresh MSE without noise at 15 and 40 weights",
          *(f"{value:.2f}" for value in clean))
    assert np.allclose(clean, [0.40, 4.59], rtol=0, atol=0.0051), clean
    assert clean[1] > 10 * clean[0], clean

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
