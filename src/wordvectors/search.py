"""Search: BM25, exact cosine search, a faster approximate index, and a way to combine rankings."""
import numpy as np
from scipy import sparse

from .sentence import normalise


class BM25:
    def __init__(self, texts, size, k1=1.5, b=0.75):
        lengths = np.array([len(t) for t in texts])
        rows = np.repeat(np.arange(len(texts)), lengths)
        tf = sparse.csr_matrix((np.ones(len(rows)), (rows, np.concatenate(texts).astype(int))), (len(texts), size))
        tf.sum_duplicates()
        df = np.bincount(tf.indices, minlength=size)
        idf = np.log(1 + (len(texts) - df + 0.5) / (df + 0.5))
        penalty = k1 * (1 - b + b * lengths / lengths.mean())
        c = tf.tocoo()
        self.weights = sparse.csr_matrix((idf[c.col] * c.data * (k1 + 1) / (c.data + penalty[c.row]), (c.row, c.col)), tf.shape)

    def scores(self, queries):
        rows = np.repeat(np.arange(len(queries)), [len(q) for q in queries])
        q = sparse.csr_matrix((np.ones(len(rows)), (rows, np.concatenate(queries).astype(int))),
                              (len(queries), self.weights.shape[1]))
        return (q @ self.weights.T).toarray()


def top_k(scores, k):
    """Best k columns per row, best first."""
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1, kind="stable")
    return np.take_along_axis(part, order, 1)


def reciprocal_rank_fusion(*score_tables, k=60):
    """Combine rankings by position, so scores on different scales can be mixed."""
    total = 0
    for s in score_tables:
        rank = np.argsort(np.argsort(-s, axis=1, kind="stable"), axis=1)
        total = total + 1 / (k + rank + 1)
    return total


class ClusterIndex:
    """Group vectors with k-means, then search only the groups nearest to the query."""

    def __init__(self, vectors, clusters=32, iterations=15, seed=0):
        self.vectors = normalise(vectors)
        rng = np.random.default_rng(seed)
        self.centres = self.vectors[rng.choice(len(vectors), clusters, replace=False)]
        for _ in range(iterations):
            label = (self.vectors @ self.centres.T).argmax(1)
            for c in range(clusters):
                if (label == c).any():
                    self.centres[c] = normalise(self.vectors[label == c].sum(0))
        label = (self.vectors @ self.centres.T).argmax(1)
        self.members = [np.flatnonzero(label == c) for c in range(clusters)]

    def search(self, query, k=10, probe=4):
        query = normalise(query)
        near = np.argsort(-(self.centres @ query))[:probe]
        ids = np.concatenate([self.members[c] for c in near])
        scores = self.vectors[ids] @ query
        return ids[np.argsort(-scores)[:k]], len(ids)
