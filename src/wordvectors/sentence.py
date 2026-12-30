"""Sentence vectors: a weighted average of word vectors, then the same thing trained for search."""
import numpy as np
from scipy import sparse


def normalise(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def inverse_document_frequency(texts, size):
    df = np.bincount(np.concatenate([np.unique(t) for t in texts if len(t)]), minlength=size)
    return np.log((len(texts) + 1) / (df + 1)) + 1


def bags(texts, idf):
    """One row per text. Repeated words count less each time; rare words count more."""
    rows = [np.unique(np.array(t, dtype=np.int64), return_counts=True) for t in texts]
    indptr = np.concatenate(([0], np.cumsum([len(r[0]) for r in rows])))
    words = np.concatenate([r[0] for r in rows])
    counts = np.concatenate([r[1] for r in rows])
    m = sparse.csr_matrix(((1 + np.log(np.maximum(counts, 1))) * idf[words], words, indptr),
                          shape=(len(texts), len(idf)))
    norm = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
    return (sparse.diags(1 / np.maximum(norm, 1e-9)) @ m).tocsr().astype(np.float32)


def contrastive_loss_and_grad(E, q_bag, d_bag, scale=20.0):
    """InfoNCE: each query should score its own document above every other one in the batch.

    Returns the loss and its gradient with respect to the word vectors E.
    """
    qu, du = q_bag @ E, d_bag @ E
    qn, dn = (np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9) for x in (qu, du))
    q, d = qu / qn, du / dn
    s, n = scale * q @ d.T, len(q)
    rows, cols = (np.exp(s - s.max(axis=a, keepdims=True)) for a in (1, 0))
    rows, cols = rows / rows.sum(1, keepdims=True), cols / cols.sum(0, keepdims=True)
    i = np.arange(n)
    loss = -(np.log(rows[i, i] + 1e-12) + np.log(cols[i, i] + 1e-12)).mean() / 2
    ds = scale * (rows + cols - 2 * np.eye(n)) / (2 * n)
    dq, dd = ds @ d, ds.T @ q
    # Gradient through u / |u|: remove the part that only changes length.
    dqu = (dq - (dq * q).sum(1, keepdims=True) * q) / qn
    ddu = (dd - (dd * d).sum(1, keepdims=True) * d) / dn
    return loss, q_bag.T @ dqu + d_bag.T @ ddu


def train_encoder(E, q_bags, d_bags, epochs=8, batch=256, lr=2e-3, seed=0):
    """Adam on the word vectors, starting from the ones already learned."""
    rng = np.random.default_rng(seed)
    E = (E / np.linalg.norm(E, axis=1).mean()).astype(np.float32)
    m, v, t, losses = np.zeros_like(E), np.zeros_like(E), 0, []
    for _ in range(epochs):
        order, total, steps = rng.permutation(q_bags.shape[0]), 0.0, 0
        for i in range(0, len(order) - batch + 1, batch):
            j = order[i:i + batch]
            loss, g = contrastive_loss_and_grad(E, q_bags[j], d_bags[j])
            t += 1
            m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
            E = E - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            total, steps = total + loss, steps + 1
        losses.append(total / max(steps, 1))
    return E.astype(np.float32), losses
