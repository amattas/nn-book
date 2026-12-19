"""Fit the best linear denoiser on a Gaussian and integrate its flow."""
import numpy as np
rng = np.random.default_rng(21)
noise, data = rng.normal(size=(2, 50000))
data *= 2
x = 0.8*data + 0.6*noise
w = (x @ noise)/(x @ x)
print("fitted noise coefficient", w, "population", .6/2.92)
assert abs(w-.6/2.92) < .01

# Path (1-t)*noise + t*data. The optimal velocity is a(t)*x.
def a(t):
    return (4*t-(1-t))/((1-t)**2+4*t**2)

def scale(n):
    y = 1.
    for i in range(n):
        y += y*a(i/n)/n
    return y

errors = []
for n in (1, 4, 16, 64, 256):
    s = scale(n)
    print(n, "Euler steps, scale", s, "sample std", (s*noise).std())
    errors.append(abs(s-2))
assert scale(1)==0 and errors[-1]<.02 and np.all(np.diff(errors)<0)
