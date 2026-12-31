# How Words Become Vectors

Computers work with numbers, so text has to become numbers first. This project builds that step from scratch in NumPy, from simple counting to vectors trained for search, and measures each method on the same tests.

No deep learning library is used. Every gradient is written out by hand and checked numerically.

![Skip-gram vectors on a 2-D map](results/word_map.png)

*Words the model learned to place together, without being told any groups. The colours were added afterwards.*

## The methods

![From documentation to search by meaning](images/how-it-works.png)

| Method | Idea | Code |
|---|---|---|
| PPMI + SVD | Count which words appear together more than chance, then compress | [counts.py](src/wordvectors/counts.py) |
| GloVe | Fit vectors so their dot product predicts the count | [neural.py](src/wordvectors/neural.py) |
| Skip-gram (Word2Vec) | Learn to predict a word's neighbours | [neural.py](src/wordvectors/neural.py) |
| Subword (FastText) | Build words from character pieces, so new words get a vector too | [neural.py](src/wordvectors/neural.py) |
| Trained for search | Start from skip-gram, then learn to match summaries to documents | [sentence.py](src/wordvectors/sentence.py) |

## Results

Trained on 6,413 docstrings (1.18 million words) from NumPy, SciPy, scikit-learn, pandas and Matplotlib. Tested on 1,704 docstrings from source files that were held out.

### Does it know which words are related?

Pick the partner of a word out of 10 options, for 60 pairs such as *row / column*. Guessing scores 10%.

| PPMI + SVD | Skip-gram | Subword | GloVe |
|---|---|---|---|
| **93.7%** | 92.7% | 90.3% | 89.4% |

I wrote the pairs by hand to suit technical text, before scoring anything. This is not a standard benchmark, so the numbers cannot be compared with published ones.

### Can it find the right document?

Given the one-line summary of a function, find its full description among 1,704.

![Search results](results/search.png)

| Method | First result right | In top 10 | nDCG@10 |
|---|---|---|---|
| **BM25 (keywords)** | **38.8%** | 73.7% | **0.56** |
| BM25 + trained, combined | 37.6% | **76.6%** | 0.55 |
| Trained for search | 29.1% | 68.4% | 0.48 |
| Subword, averaged | 21.0% | 55.0% | 0.37 |
| Skip-gram, averaged | 19.8% | 54.6% | 0.36 |
| PPMI, averaged | 18.1% | 53.3% | 0.34 |
| GloVe, averaged | 13.3% | 38.4% | 0.25 |

What I take from this:

- **Counting is hard to beat on small data.** The oldest method won the related-words test.
- **Training for the task matters more than the choice of word vectors.** Ten seconds of training for search raised nDCG from 0.36 to 0.48.
- **Keyword search still won.** Summaries and descriptions of code share exact words, which suits BM25. Combining the two found slightly more in the top 10 but did not improve the ranking overall.

### Smaller tests

- **Misspelled words.** With two letters swapped (`histogram` → `hsitogram`), the subword method still finds the original as its nearest word 25% of the time, and in the top five 51% of the time. The other methods cannot handle unknown words at all.
- **Faster search.** Grouping vectors into 32 clusters and searching the nearest 4 finds 91% of the true top 10 while looking at 14% of the documents.

### Where it goes wrong

The nearest neighbours of *classifier* are sensible (*regressor*, *calibrated*, *bagging*). For *nan* they are *aapl*, *konqueror*, *goog* and *bee*, which are values from example tables in the pandas documentation. The vectors learn whatever is in the text, including its accidents.

## Code map

![Every file and function](docs/code-map.png)

Each box is a file. Orange boxes are the ones you run, and arrows show which file uses which. **[Read the full guide](docs/CODE_MAP.md)** for what each of the 39 functions, classes and methods does, why it is there, and what uses it.

## Run it

```bash
pip install -e .[corpus,dev]
python -m pytest                   # 13 tests, a few seconds
python -m wordvectors.experiment   # about 12 minutes on a laptop CPU
python -m wordvectors.plots
```

Nothing is downloaded: the text comes from the packages themselves, so results change a little with their versions. All results use one random seed. Words seen fewer than five times in training are ignored by every method, including BM25.

## References

- Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality* (2013)
- Levy and Goldberg, *Neural Word Embedding as Implicit Matrix Factorization* (2014)
- Pennington et al., *GloVe: Global Vectors for Word Representation* (2014)
- Bojanowski et al., *Enriching Word Vectors with Subword Information* (2017)
