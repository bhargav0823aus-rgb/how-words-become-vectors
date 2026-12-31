# Code map: Word Embeddings From Scratch

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [corpus.py](../src/wordvectors/corpus.py) | Finds training text inside installed Python packages. | nothing else here |
| [counts.py](../src/wordvectors/counts.py) | Word vectors from counting. | nothing else here |
| [neural.py](../src/wordvectors/neural.py) | Word vectors from prediction, with hand-written gradients. | nothing else here |
| [sentence.py](../src/wordvectors/sentence.py) | Vectors for whole sentences. | nothing else here |
| [search.py](../src/wordvectors/search.py) | Finds the best documents for a query. | [sentence.py](#sentencepy) |
| [related_words.py](../src/wordvectors/related_words.py) | Sixty pairs of related words, written by hand before any scoring. | nothing else here |
| [experiment.py](../src/wordvectors/experiment.py) | Trains every method and runs every test. | [corpus.py](#corpuspy), [counts.py](#countspy), [neural.py](#neuralpy), [related_words.py](#related_wordspy), [search.py](#searchpy), [sentence.py](#sentencepy) |
| [plots.py](../src/wordvectors/plots.py) | Draws the word map and the search results. | [sentence.py](#sentencepy) |

## corpus.py

Finds training text inside installed Python packages.

The text comes from the documentation inside Python packages that are installed for this purpose. For each function, the first line serves as a question and the rest as the document that has to be found. Whole source files are kept aside for testing.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`tokenize()`](../src/wordvectors/corpus.py#L17) | Splits text into lower-case words<br>*Takes* `text` | Used everywhere in this project | `load` |
| [`_docstrings()`](../src/wordvectors/corpus.py#L21) | Goes through a package and returns every docstring<br>*Takes* `package` | The training text, with nothing to download | `load` |
| [`load()`](../src/wordvectors/corpus.py#L41) | Turns each docstring into a query and a document, split by source file<br>*Takes* `packages=PACKAGES` | No test text is ever seen in training | `main` in experiment.py |
| [`class Vocab`](../src/wordvectors/corpus.py#L59) | Gives every common word a number | All methods work with numbers | `main` in experiment.py |
| [`.__init__()`](../src/wordvectors/corpus.py#L60) | Counts the words and drops rare ones<br>*Takes* `texts`, `min_count=5` | Rare words cannot be learned well | runs when you create one |
| [`.__len__()`](../src/wordvectors/corpus.py#L66) | Says how many words there are | Sets the size of the tables | runs for `len(x)` |
| [`.encode()`](../src/wordvectors/corpus.py#L69) | Turns words into numbers<br>*Takes* `tokens` | Unknown words are skipped | `main` in experiment.py |

## counts.py

Word vectors from counting.

Three short functions, one after the other: count the neighbours, compare the counts with chance, and compress the table. There is nothing to train, so it takes only two seconds.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`cooccurrence()`](../src/wordvectors/counts.py#L7) | Counts how often words appear near each other<br>*Takes* `texts`, `size`, `window=5` | The raw material for two of the methods | `main` in experiment.py |
| [`ppmi()`](../src/wordvectors/counts.py#L19) | Keeps only the pairs that meet more often than by chance<br>*Takes* `counts`, `smoothing=0.75` | Plain counts are ruled by words like "the" | `ppmi_svd` |
| [`ppmi_svd()`](../src/wordvectors/counts.py#L29) | Compresses the large table into short vectors<br>*Takes* `counts`, `dim=100`, `seed=0` | The oldest method here, and a strong one | `main` in experiment.py |

## neural.py

Word vectors from prediction, with hand-written gradients.

Every method here has a function that returns the loss and its gradients, and a loop that uses it. The two are kept apart so that the gradients can be tested on their own.

`AdaGrad` only touches the rows of words that appeared in the current batch. With 7,565 words and small batches, changing the whole table each time would be a waste.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`sigmoid()`](../src/wordvectors/neural.py#L8) | Squashes any score into a chance between 0 and 1<br>*Takes* `x` | Skip-gram asks "do these two words belong together?" and needs a chance as the answer | `sgns_loss_and_grads` |
| [`sgns_loss_and_grads()`](../src/wordvectors/neural.py#L12) | The loss and gradients of skip-gram<br>*Takes* `h`, `positive`, `negative` | The heart of Word2Vec, worked out by hand | `train_skipgram` |
| [`class AdaGrad`](../src/wordvectors/neural.py#L27) | A learning rule that slows down for busy words | Rare words need larger steps than common ones | `train_glove`, `train_skipgram` |
| [`.__init__()`](../src/wordvectors/neural.py#L30) | Stores the table and its history<br>*Takes* `param`, `lr` | The history sets the step sizes | runs when you create one |
| [`.step()`](../src/wordvectors/neural.py#L33) | Updates only the rows that were used<br>*Takes* `rows`, `grad` | Far faster than touching the whole table | `train_glove`, `train_skipgram` |
| [`training_pairs()`](../src/wordvectors/neural.py#L43) | Makes pairs of neighbouring words, skipping some very common ones<br>*Takes* `texts`, `counts`, `window`, `rng`, `subsample=0.001` | This is what skip-gram learns from | `train_skipgram` |
| [`subword_ids()`](../src/wordvectors/neural.py#L61) | Lists the character pieces of a word<br>*Takes* `word`, `buckets`, `low=3`, `high=5` | Lets the model handle words it has never seen | `subword_matrix` |
| [`subword_matrix()`](../src/wordvectors/neural.py#L67) | Says which pieces make up each word<br>*Takes* `words`, `buckets` | Turns piece vectors into word vectors | `train_skipgram`, `typo_accuracy` in experiment.py |
| [`train_skipgram()`](../src/wordvectors/neural.py#L76) | Trains skip-gram, with or without character pieces<br>*Takes* `texts`, `vocab`, `dim=100`, `window=5`, `negatives=5`, `epochs=3`, `lr=0.05`, `batch=4096` and 3 more | Gives two of the five methods | `main` in experiment.py |
| [`glove_loss_and_grads()`](../src/wordvectors/neural.py#L110) | The loss and gradients of GloVe<br>*Takes* `w`, `c`, `bw`, `bc`, `log_x`, `weight` | Fits the vectors to the log of the counts | `train_glove` |
| [`train_glove()`](../src/wordvectors/neural.py#L117) | Adjusts the vectors until they predict how often words meet<br>*Takes* `counts`, `dim=100`, `epochs=15`, `lr=0.05`, `batch=8192`, `x_max=20`, `alpha=0.75`, `seed=0` | One of the five methods. It learns from the counts, not from the text itself | `main` in experiment.py |

## sentence.py

Vectors for whole sentences.

A text becomes a row of weights, one for each word (`bags`). Multiplied by the word vectors, that gives the vector of the text. This makes training for search possible: the error can flow back from the comparison to the vector of each single word.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`normalise()`](../src/wordvectors/sentence.py#L6) | Makes every vector the same length<br>*Takes* `x` | Then only the direction matters | `ClusterIndex.__init__` in search.py, `ClusterIndex.search` in search.py, `main` in experiment.py, `main` in plots.py and 2 more |
| [`inverse_document_frequency()`](../src/wordvectors/sentence.py#L10) | Gives rare words more weight<br>*Takes* `texts`, `size` | They say more about a sentence | `main` in experiment.py |
| [`bags()`](../src/wordvectors/sentence.py#L15) | Turns texts into weighted word counts<br>*Takes* `texts`, `idf` | A sentence vector is a weighted average | `main` in experiment.py |
| [`contrastive_loss_and_grad()`](../src/wordvectors/sentence.py#L27) | Rewards a query for being closest to its own document<br>*Takes* `E`, `q_bag`, `d_bag`, `scale=20.0` | Trains the vectors for search | `train_encoder` |
| [`train_encoder()`](../src/wordvectors/sentence.py#L48) | Improves the word vectors with that loss<br>*Takes* `E`, `q_bags`, `d_bags`, `epochs=8`, `batch=256`, `lr=0.002`, `seed=0` | Gives the fifth method | `main` in experiment.py |

## search.py

Finds the best documents for a query.

Keyword search and search by meaning give scores on different scales, so they cannot simply be added. `reciprocal_rank_fusion` avoids the problem and only looks at the places in the two lists.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BM25`](../src/wordvectors/search.py#L8) | Ranks documents by the words they share with a query | The keyword baseline, and hard to beat | `main` in experiment.py |
| [`.__init__()`](../src/wordvectors/search.py#L9) | Works out the weight of every word in every document<br>*Takes* `texts`, `size`, `k1=1.5`, `b=0.75` | All the slow work is done once | runs when you create one |
| [`.scores()`](../src/wordvectors/search.py#L20) | Scores all documents for some queries<br>*Takes* `queries` | One large multiplication | `main` in experiment.py |
| [`top_k()`](../src/wordvectors/search.py#L27) | Finds the best few without sorting everything<br>*Takes* `scores`, `k` | Faster when there are many documents | `main` in experiment.py, `typo_accuracy` in experiment.py |
| [`reciprocal_rank_fusion()`](../src/wordvectors/search.py#L34) | Combines rankings by position<br>*Takes* `*score_tables`, `k=60` | Lets keyword and vector search work together | `main` in experiment.py |
| [`class ClusterIndex`](../src/wordvectors/search.py#L43) | Groups the vectors, so that a search looks at only some of them | Trades a little accuracy for speed | `main` in experiment.py |
| [`.__init__()`](../src/wordvectors/search.py#L46) | Sorts the vectors into groups of neighbours with k-means<br>*Takes* `vectors`, `clusters=32`, `iterations=15`, `seed=0` | The slow part, done once, so that every later search is quick | runs when you create one |
| [`.search()`](../src/wordvectors/search.py#L58) | Looks only in the groups nearest to the query<br>*Takes* `query`, `k=10`, `probe=4` | Finds 91% of what a full search finds, while reading 14% of the documents | `main` in experiment.py |

## related_words.py

Sixty pairs of related words, written by hand before any scoring.

The pairs were written down before any method was scored. Otherwise it would have been tempting to choose pairs that make the results look good.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|

## experiment.py

Trains every method and runs every test.

One long program that trains each method, runs the same tests on all of them, and writes everything into one results file.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`related_word_accuracy()`](../src/wordvectors/experiment.py#L19) | Asks each method to pick a word's partner out of ten<br>*Takes* `vectors`, `vocab`, `choices=10`, `trials=50`, `seed=0` | Tests whether similar words are close together | `main` |
| [`search_scores()`](../src/wordvectors/experiment.py#L30) | Scores a search, with a margin of error<br>*Takes* `scores`, `seed=0` | Tests whether the vectors are useful | `main` |
| [`typo_accuracy()`](../src/wordvectors/experiment.py#L42) | Misspells words and looks for the original<br>*Takes* `word_vectors`, `piece_vectors`, `vocab`, `n=500`, `seed=0` | Tests the character pieces | `main` |
| [`main()`](../src/wordvectors/experiment.py#L60) | Runs everything and saves the results | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the word map and the search results.

For the map, the 100 numbers of each vector have to be squeezed into two. Such a map is good for getting an impression, but distances on it should not be taken too seriously.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/wordvectors/plots.py#L20) | Draws the word map and the search results<br>*Takes* `artifacts='artifacts'`, `results='results'` | Produces the pictures in the README | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_wordvectors.py](../tests/test_wordvectors.py)**

- Skipgram gradients
- Glove gradients
- Contrastive gradient
- Cooccurrence counts by hand
- Ppmi is zero for unrelated words
- Skipgram learns which words go together
- Subwords overlap for similar spelling
- Bm25 prefers the matching text
- Cluster index is exact when every cluster is searched
- Fusion rewards agreement
- Bags have unit length and tokenizer is simple
