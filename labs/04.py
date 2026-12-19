"""A tiny lexical index, its cosine gradient, and a rank-one projection."""
import numpy as np
from collections import Counter

docs = ['log disk disk', 'log disk cache', 'log cache', 'log tape']
vocab = sorted(set(' '.join(docs).split()))
def counts(text):
    c = Counter(text.split())
    return np.array([c[w] for w in vocab], dtype=float)
C = np.stack([counts(d) for d in docs], axis=1)
idf = np.log(len(docs)/np.count_nonzero(C,axis=1))
A = idf[:,None]*C
def normalize(X):
    n = np.linalg.norm(X,axis=0)
    if np.any(n == 0):
        raise ValueError('No searchable terms')
    return X/n
def retrieve(query):
    return normalize(A).T @ normalize(idf*counts(query))

if __name__ == '__main__':
    print(vocab, idf)
    scores = retrieve('disk')
    print('disk', scores)
    assert np.allclose(scores,[1,2**-0.5,0,0])
    assert np.allclose(retrieve('disk disk'),scores)
    for bad in ('log','ssd'):
        try:
            retrieve(bad)
        except ValueError as err:
            print(bad,err)
        else:
            raise AssertionError('zero query accepted')
    q = np.array([1.,0.])
    x = np.array([1.,1.])
    def score(y):
        return q @ normalize(y)
    grad = (q-score(x)*normalize(x))/np.linalg.norm(x)
    eps = 1e-5
    numeric = [(score(x+d*eps)-score(x-d*eps))/(2*eps) for d in np.eye(2)]
    print('gradient',grad)
    assert np.allclose(numeric, grad)
    B = np.array([[1.,1.,0.],[0.,1.,1.]])
    U,s,Vt = np.linalg.svd(B,full_matrices=False)
    approx = (U[:,:1]*s[:1])@Vt[:1,:]
    print('singular values',s,'reconstruction',approx,sep='\n')
    assert np.allclose(approx,[[.5,1,.5],[.5,1,.5]])
    assert np.isclose(np.linalg.norm(B-approx)**2, sum(s[1:]**2))
