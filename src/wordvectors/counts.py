"""Vectors from counting: which words appear near which."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds


def cooccurrence(texts, size, window=5):
    """Symmetric counts. A neighbour at distance k adds 1/k, so closer words matter more."""
    flat = np.concatenate([np.array(t, dtype=np.int64) for t in texts])
    doc = np.repeat(np.arange(len(texts)), [len(t) for t in texts])
    total = sparse.csr_matrix((size, size))
    for k in range(1, window + 1):
        same = doc[:-k] == doc[k:]
        a, b = flat[:-k][same], flat[k:][same]
        total = total + sparse.csr_matrix((np.full(len(a), 1 / k), (a, b)), shape=(size, size))
    return (total + total.T).tocsr()


def ppmi(counts, smoothing=0.75):
    """Positive pointwise mutual information: how much more often a pair occurs than by chance."""
    c = counts.tocoo()
    row = np.asarray(counts.sum(1)).ravel()
    col = np.asarray(counts.sum(0)).ravel() ** smoothing  # stops rare words getting inflated scores
    value = np.log(c.data / row[c.row] / (col[c.col] / col.sum()))
    keep = value > 0
    return sparse.csr_matrix((value[keep], (c.row[keep], c.col[keep])), shape=counts.shape)


def ppmi_svd(counts, dim=100, seed=0):
    start = np.random.default_rng(seed).normal(size=min(counts.shape))
    u, s, _ = svds(ppmi(counts), k=dim, v0=start)
    return u * np.sqrt(s)
