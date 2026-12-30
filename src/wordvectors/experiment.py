"""Train every method on the same text and score them on the same tests."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .corpus import Vocab, load
from .counts import cooccurrence, ppmi_svd
from .neural import subword_matrix, train_glove, train_skipgram
from .related_words import PAIRS
from .search import BM25, ClusterIndex, reciprocal_rank_fusion, top_k
from .sentence import bags, inverse_document_frequency, normalise, train_encoder

BUCKETS = 50_000


def related_word_accuracy(vectors, vocab, choices=10, trials=50, seed=0):
    """Pick the related word out of 10 options, 9 of them random common words."""
    v, rng = normalise(vectors), np.random.default_rng(seed)
    pairs = [(vocab.index[a], vocab.index[b]) for a, b in PAIRS if a in vocab.index and b in vocab.index]
    common, hits = np.arange(100, 2000), []
    for a, b in pairs + [(b, a) for a, b in pairs]:
        others = rng.choice(common[(common != a) & (common != b)], (trials, choices - 1))
        hits.append(((v[others] @ v[a]).max(1) < v[b] @ v[a]).mean())
    return float(np.mean(hits)), len(pairs)


def search_scores(scores, seed=0):
    """The right document for query i is document i. Intervals come from resampling queries."""
    right = scores[np.arange(len(scores)), np.arange(len(scores))][:, None]
    rank = (scores > right).sum(1) + ((scores == right).sum(1) - 1) / 2  # ties count as average luck
    ndcg = np.where(rank < 10, 1 / np.log2(rank + 2), 0)
    rng = np.random.default_rng(seed)
    boot = [ndcg[rng.integers(0, len(ndcg), len(ndcg))].mean() for _ in range(1000)]
    return {"recall@1": round(float((rank < 1).mean()), 3), "recall@10": round(float((rank < 10).mean()), 3),
            "ndcg@10": round(float(ndcg.mean()), 3),
            "ndcg@10_95ci": [round(float(x), 3) for x in np.percentile(boot, (2.5, 97.5))]}


def typo_accuracy(word_vectors, piece_vectors, vocab, n=500, seed=0):
    """Swap two neighbouring letters to make an unknown word. Is the original its nearest neighbour?"""
    rng, typos, originals = np.random.default_rng(seed), [], []
    long_words = [w for w in vocab.words[:4000] if len(w) >= 6]
    for w in rng.permutation(long_words):
        i = int(rng.integers(1, len(w) - 2))
        typo = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        if typo not in vocab.index:
            typos.append(typo), originals.append(vocab.index[w])
        if len(typos) == n:
            break
    query = normalise(subword_matrix(typos, BUCKETS) @ piece_vectors)
    best = top_k(query @ normalise(word_vectors).T, 5)
    truth = np.array(originals)[:, None]
    return {"top1": round(float((best[:, :1] == truth).mean()), 3),
            "top5": round(float((best == truth).any(1).mean()), 3), "typos": len(typos)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="artifacts")
    a = p.parse_args()
    Path(a.results).mkdir(exist_ok=True), Path(a.out).mkdir(exist_ok=True)
    data = load()
    vocab = Vocab([q + d for q, d in data["train"]])
    train = [vocab.encode(q + d) for q, d in data["train"]]
    counts = cooccurrence(train, len(vocab))
    print(f"{len(data['train'])} train and {len(data['test'])} test docstrings, "
          f"{sum(map(len, train)):,} words, vocabulary {len(vocab):,}", flush=True)

    vectors, losses, seconds = {}, {}, {}
    t = time.time()

    def done(name):
        nonlocal t
        seconds[name], t = round(time.time() - t), time.time()
        print(name, f"{seconds[name]}s", [round(float(x), 3) for x in losses.get(name, [])], flush=True)

    vectors["ppmi"] = ppmi_svd(counts, a.dim)
    done("ppmi")
    vectors["glove"], losses["glove"] = train_glove(counts, a.dim)
    done("glove")
    vectors["skipgram"], losses["skipgram"] = train_skipgram(train, vocab, a.dim, epochs=a.epochs)
    done("skipgram")
    vectors["subword"], pieces, losses["subword"] = train_skipgram(train, vocab, a.dim, epochs=a.epochs, buckets=BUCKETS)
    done("subword")

    q_test, d_test = ([vocab.encode(x[i]) for x in data["test"]] for i in (0, 1))
    keep = [i for i in range(len(q_test)) if q_test[i] and d_test[i]]
    q_test, d_test = [q_test[i] for i in keep], [d_test[i] for i in keep]
    q_train, d_train = ([vocab.encode(x[i]) for x in data["train"]] for i in (0, 1))
    idf = inverse_document_frequency(d_train, len(vocab))
    Q, D = bags(q_test, idf), bags(d_test, idf)

    words, search = {}, {}
    for name, v in vectors.items():
        acc, n_pairs = related_word_accuracy(v, vocab)
        words[name] = round(acc, 3)
        search[f"{name}, averaged"] = search_scores(normalise(Q @ v) @ normalise(D @ v).T)
    E, losses["contrastive"] = train_encoder(vectors["skipgram"], bags(q_train, idf), bags(d_train, idf))
    done("contrastive")
    dense = normalise(Q @ E) @ normalise(D @ E).T
    bm25 = BM25(d_test, len(vocab)).scores(q_test)
    search["trained for search"] = search_scores(dense)
    search["BM25 (keywords)"] = search_scores(bm25)
    search["BM25 + trained, combined"] = search_scores(reciprocal_rank_fusion(bm25, dense))

    index, approx, queries = ClusterIndex(D @ E), {}, Q @ E
    exact = top_k(dense, 10)
    for probe in (1, 4, 8):
        found = [index.search(q, 10, probe) for q in queries]
        approx[f"probe {probe} of 32"] = {
            "same_top10": round(float(np.mean([len(set(f[0]) & set(e)) / 10 for f, e in zip(found, exact)])), 3),
            "share_scanned": round(float(np.mean([f[1] for f in found]) / len(d_test)), 3)}

    v = normalise(vectors["skipgram"])
    neighbours = {w: [vocab.words[i] for i in np.argsort(-(v @ v[vocab.index[w]]))[1:6]]
                  for w in ("eigenvalues", "monday", "scatter", "classifier", "nan", "fourier") if w in vocab.index}
    report = {"corpus": {"train_docstrings": len(train), "test_docstrings": len(keep), "train_words": sum(map(len, train)),
                         "vocabulary": len(vocab)},
              "related_words": {"pairs": n_pairs, "chance": 0.1, "accuracy": words}, "search": search,
              "typos_subword": typo_accuracy(vectors["subword"], pieces, vocab),
              "approximate_index": approx, "neighbours_skipgram": neighbours, "train_seconds": seconds}
    Path(a.results, "metrics.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(Path(a.out, "vectors.npz"), words=np.array(vocab.words), encoder=E,
                        **{k: np.asarray(x, np.float32) for k, x in vectors.items()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
