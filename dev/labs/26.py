# SPDX-License-Identifier: MIT
"""Lab 26. A toy paired retrieval task, a query that reads patches and a linear Mixer.

Fit a linear image-to-text projection (only the image side is trained), copy one
caption over another, then let a query about the chair read the patches of two photos.

Try: Set STEPS to 0. Which captions does the untrained table retrieve once caption 1 is a copy of caption 0?
"""
import numpy as np

STEPS = 60
rng = np.random.default_rng(22)
images = np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
texts = np.roll(images, 1, axis=0)
W = np.eye(2) + 0.1*rng.normal(size=(2,2))
def softmax(a):
    e = np.exp(a-a.max(axis=1, keepdims=True))
    return e/e.sum(axis=1, keepdims=True)

def evaluate(W, target):
    # Four rows of two features. Scores compare each image with all four captions.
    h = images @ W.T
    lengths = np.linalg.norm(h, axis=1, keepdims=True)
    u = h/lengths
    scores = u @ target.T / .25
    p, q = softmax(scores), softmax(scores.T)
    loss = -0.5*(np.log(np.diag(p))+np.log(np.diag(q))).mean()
    ds = (p+q.T-2*np.eye(4))/8
    du = ds @ target / .25
    dh = (du-u*(du*u).sum(axis=1, keepdims=True))/lengths
    return loss, dh.T @ images, p.argmax(axis=1), scores, p

numeric = np.zeros_like(W)
for index in np.ndindex(W.shape):
    d = np.zeros_like(W)
    d[index] = 1e-5
    numeric[index] = (evaluate(W+d, texts)[0]-evaluate(W-d, texts)[0])/2e-5
grad = evaluate(W, texts)[1]
assert np.allclose(numeric, grad, rtol=1e-5, atol=1e-8), f"{numeric=}, {grad=}"
for step in range(STEPS+1):
    loss, grad, ids, _, _ = evaluate(W,texts)
    if step in (0, 10, STEPS):
        print(f"step {step} loss {loss:.6f} retrieval {ids}")
    if step == 0:
        assert np.array_equal(ids, [1, 2, 3, 0]), f"{ids=}"
    if step == 10:
        assert round(loss, 4) == 0.0744 and np.array_equal(ids, np.arange(4)), f"{loss=}, {ids=}"
    if step < STEPS:
        W -= .15*grad
if STEPS == 60:
    assert round(loss, 4) == 0.0365, f"{loss=}"
    assert np.array_equal(ids, np.arange(4)), f"{ids=}"
duplicate = texts.copy()
duplicate[1] = duplicate[0]
_, _, pred, scores, probabilities = evaluate(W, duplicate)
print("with duplicate captions", pred)
print("image 0 probabilities", probabilities[0].round(4).tolist())
# argmax returns the first maximum in row 0, a tie.
assert probabilities[0, 0] == probabilities[0, 1], f"{probabilities[0]=}"
if STEPS == 60:
    print("image 1 probabilities", probabilities[1].round(4).tolist())
    assert np.array_equal(probabilities[1].round(2), [.30, .30, .39, .01]), probabilities[1]
    top = probabilities.max(axis=1, keepdims=True)
    assert np.array_equal((probabilities == top).sum(axis=1), [2, 1, 1, 1]), f"{probabilities=}"
    assert np.array_equal(pred, [0, 2, 2, 3]), f"{pred=}"
assert np.array_equal(scores[:, 0], scores[:, 1]), f"{scores=}"
assert np.all(probabilities[:, :2] <= 0.5), f"{probabilities=}"
if STEPS == 60:
    assert np.all(probabilities[0, :2].round(3) == 0.496), f"{probabilities=}"

# A query reads patches. Features per patch: black fur, white fur, chair edge across fur.
photo_a = np.array([[1., 0., 1.], [0., 1., 0.], [0., 0., 0.]])
photo_b = np.array([[1., 0., 0.], [0., 1., 1.], [0., 0., 0.]])
query = np.array([0., 0., 2.])  # "behind the chair": look for the chair's edge
# Averaging the patches gives both photos the same vector.
assert np.array_equal(photo_a.mean(axis=0), photo_b.mean(axis=0)), "pooled vectors differ"

def read(patches):
    weights = softmax((patches @ query)[None, :])[0]
    return weights, weights @ patches

answers = []
for name, photo in (("A", photo_a), ("B", photo_b)):
    weights, result = read(photo)
    answers.append(["black dog", "white dog"][int(np.argmax(result[:2]))])
    print(f"photo {name} weights {weights.round(3).tolist()} read {result.round(3).tolist()} -> {answers[-1]}")
weights_a, result_a = read(photo_a)
assert np.array_equal(weights_a.round(3), [0.787, 0.107, 0.107]), f"{weights_a=}"
assert np.array_equal(result_a.round(3), [0.787, 0.107, 0.787]), f"{result_a=}"
assert answers == ["black dog", "white dog"], f"{answers=}"

# Linear special case of the two residual mixing operations.
patches = np.array([[2., 0.], [0., 4.]])
spatial = np.array([[0., .5], [.5, 0.]])
channels = np.array([[0., 1.], [0., 0.]])
mixed = patches + spatial @ patches
output = mixed + mixed @ channels
assert np.array_equal(mixed, [[2, 2], [1, 4]]), f"{mixed=}"
assert np.array_equal(output, [[2, 4], [1, 5]]), f"{output=}"
reverse = patches + patches @ channels
assert np.array_equal(output, reverse + spatial @ reverse), f"{output=}, {spatial=}"
print('Across patches:', mixed.tolist())
print('Across features:', output.tolist())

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
