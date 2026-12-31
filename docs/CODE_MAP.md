# Code map: How Words Become Vectors

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)

Each box is a file. Orange boxes are the ones you run. An arrow from A to B means that A uses something from B.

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

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`tokenize()`](../src/wordvectors/corpus.py#L17) | Splits text into lower-case words | Used everywhere in this project | `load` |
| [`_docstrings()`](../src/wordvectors/corpus.py#L21) | Goes through a package and returns every docstring | The training text, with nothing to download | `load` |
| [`load()`](../src/wordvectors/corpus.py#L41) | Turns each docstring into a query and a document, split by source file | No test text is ever seen in training | `main` in experiment.py |
| [`class Vocab`](../src/wordvectors/corpus.py#L59) | Gives every common word a number | All methods work with numbers | `main` in experiment.py |
| [`.__init__()`](../src/wordvectors/corpus.py#L60) | Counts the words and drops rare ones | Rare words cannot be learned well | runs when you create one |
| [`.__len__()`](../src/wordvectors/corpus.py#L66) | Says how many words there are | Sets the size of the tables | runs for `len(x)` |
| [`.encode()`](../src/wordvectors/corpus.py#L69) | Turns words into numbers | Unknown words are skipped | any code that has one |

## counts.py

Word vectors from counting.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`cooccurrence()`](../src/wordvectors/counts.py#L7) | Counts how often words appear near each other | The raw material for two of the methods | `main` in experiment.py |
| [`ppmi()`](../src/wordvectors/counts.py#L19) | Keeps only the pairs that meet more often than by chance | Plain counts are ruled by words like "the" | `ppmi_svd` |
| [`ppmi_svd()`](../src/wordvectors/counts.py#L29) | Compresses the large table into short vectors | The oldest method here, and a strong one | `main` in experiment.py |

## neural.py

Word vectors from prediction, with hand-written gradients.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`sigmoid()`](../src/wordvectors/neural.py#L8) | Squashes any score into a chance between 0 and 1 | Skip-gram asks "do these two words belong together?" and needs a chance as the answer | `sgns_loss_and_grads` |
| [`sgns_loss_and_grads()`](../src/wordvectors/neural.py#L12) | The loss and gradients of skip-gram | The heart of Word2Vec, worked out by hand | `train_skipgram` |
| [`class AdaGrad`](../src/wordvectors/neural.py#L27) | A learning rule that slows down for busy words | Rare words need larger steps than common ones | `train_glove`, `train_skipgram` |
| [`.__init__()`](../src/wordvectors/neural.py#L30) | Stores the table and its history | The history sets the step sizes | runs when you create one |
| [`.step()`](../src/wordvectors/neural.py#L33) | Updates only the rows that were used | Far faster than touching the whole table | any code that has one |
| [`training_pairs()`](../src/wordvectors/neural.py#L43) | Makes pairs of neighbouring words, skipping some very common ones | This is what skip-gram learns from | `train_skipgram` |
| [`subword_ids()`](../src/wordvectors/neural.py#L61) | Lists the character pieces of a word | Lets the model handle words it has never seen | `subword_matrix` |
| [`subword_matrix()`](../src/wordvectors/neural.py#L67) | Says which pieces make up each word | Turns piece vectors into word vectors | `train_skipgram`, `typo_accuracy` in experiment.py |
| [`train_skipgram()`](../src/wordvectors/neural.py#L76) | Trains skip-gram, with or without character pieces | Gives two of the five methods | `main` in experiment.py |
| [`glove_loss_and_grads()`](../src/wordvectors/neural.py#L110) | The loss and gradients of GloVe | Fits the vectors to the log of the counts | `train_glove` |
| [`train_glove()`](../src/wordvectors/neural.py#L117) | Adjusts the vectors until they predict how often words meet | One of the five methods. It learns from the counts, not from the text itself | `main` in experiment.py |

## sentence.py

Vectors for whole sentences.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`normalise()`](../src/wordvectors/sentence.py#L6) | Makes every vector the same length | Then only the direction matters | `ClusterIndex.__init__` in search.py, `ClusterIndex.search` in search.py, `main` in experiment.py, `main` in plots.py and 2 more |
| [`inverse_document_frequency()`](../src/wordvectors/sentence.py#L10) | Gives rare words more weight | They say more about a sentence | `main` in experiment.py |
| [`bags()`](../src/wordvectors/sentence.py#L15) | Turns texts into weighted word counts | A sentence vector is a weighted average | `main` in experiment.py |
| [`contrastive_loss_and_grad()`](../src/wordvectors/sentence.py#L27) | Rewards a query for being closest to its own document | Trains the vectors for search | `train_encoder` |
| [`train_encoder()`](../src/wordvectors/sentence.py#L48) | Improves the word vectors with that loss | Gives the fifth method | `main` in experiment.py |

## search.py

Finds the best documents for a query.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`class BM25`](../src/wordvectors/search.py#L8) | Ranks documents by the words they share with a query | The keyword baseline, and hard to beat | `main` in experiment.py |
| [`.__init__()`](../src/wordvectors/search.py#L9) | Works out the weight of every word in every document | All the slow work is done once | runs when you create one |
| [`.scores()`](../src/wordvectors/search.py#L20) | Scores all documents for some queries | One large multiplication | any code that has one |
| [`top_k()`](../src/wordvectors/search.py#L27) | Finds the best few without sorting everything | Faster when there are many documents | `main` in experiment.py, `typo_accuracy` in experiment.py |
| [`reciprocal_rank_fusion()`](../src/wordvectors/search.py#L34) | Combines rankings by position | Lets keyword and vector search work together | `main` in experiment.py |
| [`class ClusterIndex`](../src/wordvectors/search.py#L43) | Groups the vectors, so that a search looks at only some of them | Trades a little accuracy for speed | `main` in experiment.py |
| [`.__init__()`](../src/wordvectors/search.py#L46) | Sorts the vectors into groups of neighbours with k-means | The slow part, done once, so that every later search is quick | runs when you create one |
| [`.search()`](../src/wordvectors/search.py#L58) | Looks only in the groups nearest to the query | Finds 91% of what a full search finds, while reading 14% of the documents | any code that has one |

## related_words.py

Sixty pairs of related words, written by hand before any scoring.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|

## experiment.py

Trains every method and runs every test.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`related_word_accuracy()`](../src/wordvectors/experiment.py#L19) | Asks each method to pick a word's partner out of ten | Tests whether similar words are close together | `main` |
| [`search_scores()`](../src/wordvectors/experiment.py#L30) | Scores a search, with a margin of error | Tests whether the vectors are useful | `main` |
| [`typo_accuracy()`](../src/wordvectors/experiment.py#L42) | Misspells words and looks for the original | Tests the character pieces | `main` |
| [`main()`](../src/wordvectors/experiment.py#L60) | Runs everything and saves the results | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the word map and the search results.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../src/wordvectors/plots.py#L20) | Draws the word map and the search results | Produces the pictures in the README | you, from the command line |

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
