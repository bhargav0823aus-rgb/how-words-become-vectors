"""Vectors from prediction, with every gradient written out: skip-gram, subword skip-gram, GloVe."""
import zlib

import numpy as np
from scipy import sparse


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def sgns_loss_and_grads(h, positive, negative):
    """Skip-gram with negative sampling.

    h: (batch, dim) centre vectors, positive: (batch, dim), negative: (batch, k, dim).
    Loss per pair = -log s(h.p) - sum log s(-h.n), where s is the sigmoid.
    """
    ps = sigmoid((h * positive).sum(-1))
    ns = sigmoid(np.einsum("bd,bkd->bk", h, negative))
    loss = -np.log(ps + 1e-10).sum() - np.log(1 - ns + 1e-10).sum()
    dp = (ps - 1)[:, None] * h
    dn = ns[..., None] * h[:, None, :]
    dh = (ps - 1)[:, None] * positive + np.einsum("bk,bkd->bd", ns, negative)
    return loss, dh, dp, dn


class AdaGrad:
    """Updates only the rows that were used, with a step size that shrinks for busy rows."""

    def __init__(self, param, lr):
        self.param, self.lr, self.state = param, lr, np.full_like(param, 1e-6)

    def step(self, rows, grad):
        # A row can appear many times in a batch. Multiplying by this matrix adds its gradients up.
        n = len(self.param)
        collect = sparse.csc_matrix((np.ones(len(rows), np.float32), rows, np.arange(len(rows) + 1)), (n, len(rows)))
        used = np.flatnonzero(np.bincount(rows, minlength=n))
        total = (collect @ grad)[used]
        self.state[used] += total ** 2
        self.param[used] -= self.lr * total / np.sqrt(self.state[used])


def training_pairs(texts, counts, window, rng, subsample=1e-3):
    """(centre, context) pairs. Very common words are randomly skipped, as in word2vec."""
    flat = np.concatenate([np.array(t, dtype=np.int64) for t in texts])
    doc = np.repeat(np.arange(len(texts)), [len(t) for t in texts])
    freq = np.array(counts) / sum(counts)
    keep = rng.random(len(flat)) < np.sqrt(subsample / freq[flat])
    flat, doc = flat[keep], doc[keep]
    reach = rng.integers(1, window + 1, len(flat))  # random window favours close neighbours
    centres, contexts = [], []
    for k in range(1, window + 1):
        same = doc[:-k] == doc[k:]
        for c, o in ((slice(None, -k), slice(k, None)), (slice(k, None), slice(None, -k))):
            use = same & (reach[c] >= k)
            centres.append(flat[c][use]), contexts.append(flat[o][use])
    order = rng.permutation(sum(map(len, centres)))
    return np.concatenate(centres)[order], np.concatenate(contexts)[order]


def subword_ids(word, buckets, low=3, high=5):
    padded = f"<{word}>"
    grams = {padded[i:i + n] for n in range(low, high + 1) for i in range(len(padded) - n + 1)}
    return sorted({zlib.crc32(g.encode()) % buckets for g in grams})


def subword_matrix(words, buckets):
    """Row w averages the character pieces of word w."""
    rows = [subword_ids(w, buckets) for w in words]
    lengths = np.array([len(r) for r in rows])
    data = np.repeat(1 / np.maximum(lengths, 1), lengths).astype(np.float32)
    indptr = np.concatenate(([0], lengths.cumsum()))
    return sparse.csr_matrix((data, np.concatenate(rows), indptr), shape=(len(words), buckets))


def train_skipgram(texts, vocab, dim=100, window=5, negatives=5, epochs=3, lr=0.05, batch=4096,
                   buckets=0, subsample=1e-3, seed=0):
    """Set buckets > 0 for the subword version, which returns the character-piece vectors too."""
    rng = np.random.default_rng(seed)
    n = len(vocab)
    pieces = subword_matrix(vocab.words, buckets) if buckets else None
    inner = ((rng.random((buckets or n, dim)) - 0.5) / (1 if buckets else dim)).astype(np.float32)
    outer = np.zeros((n, dim), np.float32)
    opt_in, opt_out = AdaGrad(inner, lr), AdaGrad(outer, lr)
    noise = np.array(vocab.counts, float) ** 0.75
    noise = np.cumsum(noise / noise.sum())
    losses = []
    for _ in range(epochs):
        centres, contexts = training_pairs(texts, vocab.counts, window, rng, subsample)
        total = 0.0
        for i in range(0, len(centres), batch):
            c, o = centres[i:i + batch], contexts[i:i + batch]
            neg = np.minimum(np.searchsorted(noise, rng.random((len(c), negatives))), n - 1)
            if buckets:  # work only with the character pieces that occur in this batch
                part = pieces[c]
                rows, local = np.unique(part.indices, return_inverse=True)
                part = sparse.csr_matrix((part.data, local, part.indptr), (len(c), len(rows)))
            h = part @ inner[rows] if buckets else inner[c]
            loss, dh, dp, dn = sgns_loss_and_grads(h, outer[o], outer[neg])
            total += loss
            if buckets:
                opt_in.step(rows, part.T @ dh)
            else:
                opt_in.step(c, dh)
            opt_out.step(np.concatenate((o, neg.ravel())), np.concatenate((dp, dn.reshape(-1, dim))))
        losses.append(total / len(centres))
    return (pieces @ inner, inner, losses) if buckets else (inner, losses)


def glove_loss_and_grads(w, c, bw, bc, log_x, weight):
    """Fit w.c + bw + bc to the log of the co-occurrence count, weighted by how common the pair is."""
    err = (w * c).sum(-1) + bw + bc - log_x
    g = weight * err
    return 0.5 * (weight * err ** 2).sum(), g[:, None] * c, g[:, None] * w, g


def train_glove(counts, dim=100, epochs=15, lr=0.05, batch=8192, x_max=20, alpha=0.75, seed=0):
    rng = np.random.default_rng(seed)
    x = counts.tocoo()
    log_x = np.log(x.data).astype(np.float32)
    weight = np.minimum(1, (x.data / x_max) ** alpha).astype(np.float32)
    n = counts.shape[0]
    w, c = (((rng.random((n, dim)) - 0.5) / dim).astype(np.float32) for _ in range(2))
    bw, bc = np.zeros(n, np.float32), np.zeros(n, np.float32)
    opts = [AdaGrad(p, lr) for p in (w, c, bw, bc)]
    losses = []
    for _ in range(epochs):
        order, total = rng.permutation(len(log_x)), 0.0
        for i in range(0, len(order), batch):
            j = order[i:i + batch]
            r, k = x.row[j], x.col[j]
            loss, dw, dc, db = glove_loss_and_grads(w[r], c[k], bw[r], bc[k], log_x[j], weight[j])
            for opt, rows, grad in zip(opts, (r, k, r, k), (dw, dc, db, db)):
                opt.step(rows, grad)
            total += loss
        losses.append(total / len(order))
    return w + c, losses
