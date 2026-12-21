# SPDX-License-Identifier: MIT
"""Lab 29. Two temporal reads and a sparse answer head. All parameters are synthetic.

Try: Set OWN_SHARE to .5. Can the experts still tell which event came first?
"""
import numpy as np

OWN_SHARE = .75
GAINS = np.array([4., 2., -1.])

def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def read_times(times, w):
    """Each event keeps share w of its own time and gives 1-w to the other."""
    return softmax(np.eye(2)*np.log(w/(1-w))) @ np.array(times)


def doubled_gap(times, w=.75):
    reads = read_times(times, w)
    return 2*(reads[1]-reads[0])


def answer(times, z1=np.log(3.), w=.75):
    d = doubled_gap(times, w)
    scores = np.array([z1, 0., -2.])
    active = np.argsort(-scores)[:2]
    shares = softmax(scores[active])
    a = shares @ (GAINS[active]*d)
    return 1/(1+np.exp(-a))

rows = softmax(np.array([[1000., 999.], [1., 0.]]))
assert np.allclose(rows, [np.e / (1 + np.e), 1 / (1 + np.e)]), f"{rows=}"

x = [.2, .8]
print(f"own share {OWN_SHARE}, chance the click came first {answer(x, w=OWN_SHARE):.7f}")
for w in (.51, .75):
    reads = read_times(x, w)
    assert np.isclose(reads[1]-reads[0], (2*w-1)*.6), f"{w=}, {reads=}"
    # Moving only the click by delta moves the recovered gap by -delta for every w.
    for delta in (.3, 1.):
        shifted = read_times([x[0]+delta, x[1]], w)
        recovered = (shifted[1]-shifted[0])/(2*w-1)
        assert np.isclose(recovered, .6-delta), f"{w=}, {delta=}, {recovered=}"
assert np.isclose(answer(x, w=0.5), 0.5), f"{x=}"
p = answer(x)
for times in [x, x[::-1], [0., 0.], [10.2, 10.8], [1.2, .8], [.8, .8]]:
    print(f"times {times}, chance the click came first {answer(times):.7f}")
# With these fixed weights the whole network is p = sigmoid(3.5 * (flash - click)).
for times in [x, [1.2, .8], [.3, 1.7]]:
    assert np.isclose(answer(times), 1/(1+np.exp(-3.5*(times[1]-times[0])))), f"{times=}"
tie = answer([0.8, 0.8])
early = answer([0.79, 0.8])
late = answer([0.81, 0.8])
offset = answer([1.2, 0.8])
assert np.isclose(tie, 0.5), f"{tie=}"
assert early > 0.5, f"{early=}"
assert late < 0.5, f"{late=}"
assert round(offset, 3) == 0.198, offset
assert np.isclose(offset, 1 / (1 + np.exp(1.4))), f"{offset=}"
assert np.isclose(doubled_gap([1.2, 0.8]), -0.4), "shifted gap"
assert answer([1.2, 0.8]) == offset, "running again on the same times repeats the answer"
assert np.allclose([answer(x[::-1]), answer([0.0, 0.0]), answer([10.2, 10.8])], [1 - p, 0.5, p]), f"{p=}, {x=}"
z1, h = np.log(3.), 1e-5
fd = (-np.log(answer(x, z1+h))+np.log(answer(x, z1-h)))/(2*h)
g = 1/(1+np.exp(-z1))
d = doubled_gap(x)
grad = (p-1)*(4-2)*d*g*(1-g)
print(f"router derivative {fd:.6f} {grad:.6f}")
before, after = answer(x, -1.9), answer(x, -2.1)
edge_in, edge_out = answer(x, -1.999), answer(x, -2.001)
skipped = (answer(x, -3+h)-answer(x, -3-h))/(2*h)
print(f"crossing the boundary {before:.6f} to {after:.6f}, at the tie {edge_in:.6f} to {edge_out:.6f}, skipped derivative {skipped:.6f}")
assert round(before, 3) == 0.795, f"{before=}"
assert round(after, 3) == 0.728, f"{after=}"
assert round(edge_in, 3) == 0.793 and round(edge_out, 3) == 0.728, f"{edge_in=}, {edge_out=}"
assert skipped == 0, f"{skipped=}"
assert np.isclose(fd, grad), f"{fd=}, {grad=}"
assert np.isclose(p, 0.89090318), f"{p=}"
assert round(-np.log(p), 3) == 0.116, f"{p=}"
