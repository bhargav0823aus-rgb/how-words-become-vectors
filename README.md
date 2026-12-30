# How Words Become Vectors

Text embeddings built step by step in Python, from word counts to a sentence encoder used for semantic search.

> **Status: planned.** This repo holds the design and roadmap. No code or results yet.

## Goal

Show how text becomes vectors, how each method improves on the last, and where embeddings fail. All methods are trained on the same corpus so the comparison is fair.

## Roadmap

- [ ] Count-based: co-occurrence matrix, PPMI, truncated SVD
- [ ] Word2Vec: skip-gram with negative sampling, NumPy with manual gradients
- [ ] GloVe: weighted least-squares objective
- [ ] FastText-style subword vectors for unseen words
- [ ] Sentence embeddings: mean pooling, then a small encoder with a contrastive (InfoNCE) loss
- [ ] Brute-force cosine search, then a simple approximate index
- [ ] 2-D visualisation of the learned space

## How it will be checked

| Question | Measure |
|---|---|
| Do similar words sit together? | Spearman correlation on WordSim-353 and SimLex-999 |
| Are the gradients right? | Numerical gradient check |
| Is it useful for search? | Recall@k and nDCG@10 on a small retrieval set, against BM25 |
| What bias is learned? | Word-association tests (WEAT), reported with limitations |

## Planned layout

```
src/embeddings/    counts, word2vec, glove, subword, sentence, index
tests/             gradient and behaviour tests
notebooks/         one notebook per method, plus the comparison
```
