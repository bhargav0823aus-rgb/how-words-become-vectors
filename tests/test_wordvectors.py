import numpy as np
import pytest
from scipy import sparse

from wordvectors.corpus import Vocab, tokenize
from wordvectors.counts import cooccurrence, ppmi
from wordvectors.neural import glove_loss_and_grads, sgns_loss_and_grads, subword_ids, train_skipgram
from wordvectors.search import BM25, ClusterIndex, reciprocal_rank_fusion, top_k
from wordvectors.sentence import bags, contrastive_loss_and_grad

RNG = np.random.default_rng(0)


def check_gradient(f, x, grad, eps=1e-6):
    numeric = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        keep = x[i]
        x[i] = keep + eps
        up = f()
        x[i] = keep - eps
        numeric[i] = (up - f()) / (2 * eps)
        x[i] = keep
    assert np.allclose(numeric, grad, atol=1e-6)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_skipgram_gradients(which):
    args = [RNG.normal(size=(3, 4)), RNG.normal(size=(3, 4)), RNG.normal(size=(3, 2, 4))]
    check_gradient(lambda: sgns_loss_and_grads(*args)[0], args[which], sgns_loss_and_grads(*args)[which + 1])


def test_glove_gradients():
    w, c, bw, bc = RNG.normal(size=(5, 3)), RNG.normal(size=(5, 3)), RNG.normal(size=5), RNG.normal(size=5)
    args = (w, c, bw, bc, RNG.normal(size=5), RNG.random(5))
    _, dw, dc, db = glove_loss_and_grads(*args)
    for x, g in ((w, dw), (c, dc), (bw, db), (bc, db)):
        check_gradient(lambda: glove_loss_and_grads(*args)[0], x, g)


def test_contrastive_gradient():
    E = RNG.normal(size=(8, 3))
    q, d = (sparse.csr_matrix(RNG.random((4, 8)) * (RNG.random((4, 8)) > 0.4) + 0.01) for _ in range(2))
    check_gradient(lambda: contrastive_loss_and_grad(E, q, d, 5.0)[0], E, contrastive_loss_and_grad(E, q, d, 5.0)[1])


def test_cooccurrence_counts_by_hand():
    c = cooccurrence([[0, 1, 2], [2, 0]], 3, window=2).toarray()
    assert c[0, 1] == 1 and c[1, 2] == 1 and c[0, 2] == 0.5 + 1  # distance 2 in one text, 1 in the other
    assert np.allclose(c, c.T)


def test_ppmi_is_zero_for_unrelated_words():
    independent = np.outer([4, 2, 1], [4, 2, 1]).astype(float)
    assert ppmi(sparse.csr_matrix(independent), smoothing=1.0).toarray().max() < 1e-12


def test_skipgram_learns_which_words_go_together():
    rng = np.random.default_rng(1)
    texts = [list(rng.choice(["cat", "dog", "pet"] if i % 2 else ["sun", "moon", "star"], 8)) for i in range(400)]
    vocab = Vocab(texts, 1)
    # Every word is common in a six-word vocabulary, so turn off the skipping of common words.
    v, losses = train_skipgram([vocab.encode(t) for t in texts], vocab, dim=8, epochs=8, batch=256, subsample=1.0)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    at = vocab.index
    assert losses[-1] < losses[0]
    assert v[at["cat"]] @ v[at["dog"]] > v[at["cat"]] @ v[at["moon"]] + 0.3


def test_subwords_overlap_for_similar_spelling():
    a, b, c = (set(subword_ids(w, 50_000)) for w in ("normalize", "normalise", "histogram"))
    assert len(a & b) > 5 * max(1, len(a & c))


def test_bm25_prefers_the_matching_text():
    scores = BM25([[0, 1, 2], [3, 4, 5], [0, 3, 6]], 7).scores([[4], [1, 2]])
    assert scores.argmax(1).tolist() == [1, 0]


def test_cluster_index_is_exact_when_every_cluster_is_searched():
    x = RNG.normal(size=(200, 10))
    index, q = ClusterIndex(x, clusters=8), RNG.normal(size=10)
    ids, scanned = index.search(q, 5, probe=8)
    assert scanned == 200
    assert ids.tolist() == top_k((index.vectors @ q)[None], 5)[0].tolist()


def test_fusion_rewards_agreement():
    a, b = np.array([[3.0, 2.0, 1.0]]), np.array([[10.0, 30.0, 20.0]])
    assert reciprocal_rank_fusion(a, b).argmax() == 1


def test_bags_have_unit_length_and_tokenizer_is_simple():
    assert np.allclose(np.linalg.norm(bags([[0, 1, 1], [2]], np.ones(3)).toarray(), axis=1), 1)
    assert tokenize("Compute the 2-D FFT.") == ["compute", "the", "d", "fft"]
