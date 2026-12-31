# Word Embeddings From Scratch

Computers work with numbers, so text has to become numbers first. This project builds that step from scratch in NumPy, from simple counting to vectors trained for search, and measures each method on the same tests.

No deep learning library is used. Every gradient is written out by hand and checked numerically.

![Skip-gram vectors on a 2-D map](results/word_map.png)

*Words the model learned to place together, without being told any groups. The colours were added afterwards.*

## Why words need numbers

The simplest way to turn words into numbers is to count them off: *apple* is 1, *banana* is 2, *car* is 3. But then *banana* would lie between *apple* and *car*, which means nothing.

A better way is to give each word a list of numbers, a **vector**, and to arrange things so that similar words get similar lists. Then a program can see that *mean* and *average* are close, although they share hardly any letters.

**Where does the similarity come from?** From an old observation in linguistics. In 1957 John Rupert Firth wrote that you know a word by the company it keeps. *Mean* and *average* are used in the same kinds of sentences, so they have the same neighbours. All methods on this page are built on that one idea.

**Where this is used:** in search by meaning, in recommendations ("customers also looked at..."), in sorting texts into groups, and at the entrance of every language model, where each token is turned into a vector first. Chatbots that answer from your documents usually find the right passage with vectors, too.

**A little history.** Counting words and compressing the table goes back to about 1990. In 2013 Tomáš Mikolov's team at Google published Word2Vec, which was so fast that suddenly everybody could make vectors from billions of words. GloVe followed from Stanford in 2014, and FastText from Facebook in 2016.

### The words used on this page

| Term | Meaning |
|---|---|
| Vector (embedding) | a list of numbers that stands for a word. Here it has 100 numbers |
| Neighbour (context) | a word that appears close by in the text |
| Cosine similarity | how much two vectors point in the same direction, from −1 to 1 |
| Docstring | the description that programmers write inside their code. It is the text used here |

## The methods

![From documentation to search by meaning](images/how-it-works.png)

| Method | Idea | Code |
|---|---|---|
| PPMI + SVD | Count which words appear together more than chance, then compress | [counts.py](src/wordvectors/counts.py) |
| GloVe | Fit vectors so their dot product predicts the count | [neural.py](src/wordvectors/neural.py) |
| Skip-gram (Word2Vec) | Learn to predict a word's neighbours | [neural.py](src/wordvectors/neural.py) |
| Subword (FastText) | Build words from character pieces, so new words get a vector too | [neural.py](src/wordvectors/neural.py) |
| Trained for search | Start from skip-gram, then learn to match summaries to documents | [sentence.py](src/wordvectors/sentence.py) |

## Each method, step by step

### Counting: PPMI and SVD

Suppose the text has 1,000 pairs of neighbours. *Row* is in 20 of them and *column* in 40. If they had nothing to do with each other, they would meet in 1,000 × (20 / 1,000) × (40 / 1,000) = 0.8 pairs. In fact they meet in 8.

That is 10 times as often as chance predicts, and log(10) = **2.3** is written into the table. If a pair meets less often than expected, a 0 is written. The table has 7,565 rows and columns, one for each word, and most of it is empty. SVD then squeezes each row into 100 numbers and keeps as much of the pattern as possible.

### Predicting: skip-gram

This method never builds the table. It reads pairs of neighbours and adjusts the vectors after each one:

![One step of skip-gram](images/one-step.png)

A real neighbour is pulled closer. Then a few random words are drawn, which are probably no neighbours, and pushed away. (That is called *negative sampling*.) With numbers: the word is (0.6, 0.2) and its neighbour (0.5, 0.4). Multiplied and added up, that is 0.38, and as a chance 59%. It should be 100%, so the missing 41% decides how strongly the two are pulled together.

After millions of such tiny steps, words with the same neighbours end up in the same place, because they were pulled in the same directions.

### Pieces of words: subword

*Mean* is cut into `<me`, `mea`, `ean`, `an>`, `<mea`, `mean`, `ean>`, `<mean` and `mean>`. Each piece has a vector, and the word is their average. So even a misspelled word gets a sensible place, because most of its pieces are still right.

### From words to sentences

To compare whole sentences, the vectors of their words are averaged. Rare words count more than common ones, because *covariance* says more about a text than *the*.

The best method then goes one step further. It takes 256 questions and their 256 correct documents, and compares each with each. The right pairs should get the highest score in their row and in their column. If they do not, the word vectors are moved until they do. It takes 10 seconds, and it is the principle behind most of today's search models.

## Results

Trained on 6,413 docstrings (1.18 million words) from NumPy, SciPy, scikit-learn, pandas and Matplotlib. Tested on 1,704 docstrings from source files that were held out.

### Does it know which words are related?

Pick the partner of a word out of 10 options, for 60 pairs such as *row / column*. Guessing scores 10%.

| PPMI + SVD | Skip-gram | Subword | GloVe |
|---|---|---|---|
| **93.7%** | 92.7% | 90.3% | 89.4% |

I wrote the pairs by hand to suit technical text, before scoring anything. This is not a standard benchmark, so the numbers cannot be compared with published ones.

**A look at the neighbours.** These are the words that skip-gram places closest to a few others:

| Word | Nearest neighbours |
|---|---|
| eigenvalues | eigenvectors, eig, tridiagonal, eigvals |
| monday | days, busday, eastern, busdaycalendar |
| scatter | hexbin, hexagonal, quadmesh, hist |
| fourier | fftfreq, ffts, ifft, dft |

It has never been told what a Fourier transform is. It has only seen that these words live in the same kinds of sentences.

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

**How to read the table.** *First result right* is the strictest measure: only the top place counts. *In top 10* asks whether the right document is anywhere on the first page. *nDCG@10* lies in between. It gives full credit for the first place and less for each place further down.

**What the methods cost.** Counting takes 2 seconds, GloVe 1 minute, skip-gram 3 minutes and the subword version 7. So the oldest method is also the cheapest by far.

### Smaller tests

- **Misspelled words.** With two letters swapped (`histogram` → `hsitogram`), the subword method still finds the original as its nearest word 25% of the time, and in the top five 51% of the time. The other methods cannot handle unknown words at all.
- **Faster search.** Grouping vectors into 32 clusters and searching the nearest 4 finds 91% of the true top 10 while looking at 14% of the documents.

### Where it goes wrong

The nearest neighbours of *classifier* are sensible (*regressor*, *calibrated*, *bagging*). For *nan* they are *aapl*, *konqueror*, *goog* and *bee*, which are values from example tables in the pandas documentation. The vectors learn whatever is in the text, including its accidents.

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 39 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[corpus,dev]
python -m pytest                   # 13 tests, a few seconds
python -m wordvectors.experiment   # about 12 minutes on a laptop CPU
python -m wordvectors.plots
```

Nothing is downloaded: the text comes from the packages themselves, so results change a little with their versions. All results use one random seed. Words seen fewer than five times in training are ignored by every method, including BM25.

## Questions you might ask

**Why compare directions and not distances?** A word that appears often tends to get a longer vector. Its length says how common it is, and its direction says what it means. Cosine similarity looks only at the direction. For (3, 4) and (4, 3) it is 24 / 25 = 0.96, so they are nearly the same.

**What happens with words that have two meanings?** They get one vector, somewhere in the middle. *Bank* would lie between money and rivers. Transformers solved this: they calculate a new vector for each word in each sentence.

**Why did plain keyword search win?** Because the text suits it. The short summary and the long description of a function were written by the same programmer and use the same special words. With questions from ordinary people, who do not know these words, vectors usually have a larger advantage. I have not tested that here.

**How are the gradients checked?** Each formula is compared with a small experiment: change one number a little, see how much the loss changes, and check that the formula says the same.

**What would come next?** The same methods on a text from everyday life, to see whether the order stays the same.

## References

- Mikolov et al., *Distributed Representations of Words and Phrases and their Compositionality* (2013)
- Levy and Goldberg, *Neural Word Embedding as Implicit Matrix Factorization* (2014)
- Pennington et al., *GloVe: Global Vectors for Word Representation* (2014)
- Bojanowski et al., *Enriching Word Vectors with Subword Information* (2017)
