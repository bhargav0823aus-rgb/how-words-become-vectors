"""Draw related words on a 2-D map and compare the search results."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .sentence import normalise  # noqa: E402

GROUPS = {"time": "day week month year hour minute monday".split(),
          "colour and drawing": "red blue color marker line legend colormap".split(),
          "linear algebra": "matrix eigenvalues eigenvectors determinant orthogonal vector".split(),
          "machine learning": "classifier regressor training estimator prediction labels".split()}
COLOURS = ["#2563a8", "#c2571a", "#2e7d4f", "#7b4aa3"]


def main(artifacts="artifacts", results="results"):
    saved = np.load(Path(artifacts, "vectors.npz"))
    index = {w: i for i, w in enumerate(saved["words"])}
    groups = {g: [w for w in ws if w in index] for g, ws in GROUPS.items()}
    x = normalise(saved["skipgram"])[[index[w] for ws in groups.values() for w in ws]]
    x = x - x.mean(0)
    xy = x @ np.linalg.svd(x, full_matrices=False)[2][:2].T
    fig, ax = plt.subplots(figsize=(8, 5.5))
    i = 0
    for (g, ws), colour in zip(groups.items(), COLOURS):
        ax.scatter(*xy[i:i + len(ws)].T, color=colour, label=g, s=35)
        for w, p in zip(ws, xy[i:i + len(ws)]):
            ax.annotate(w, p, xytext=(5, 3), textcoords="offset points", fontsize=9)
        i += len(ws)
    ax.set(title="Skip-gram vectors, flattened to two dimensions", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=4)
    fig.tight_layout()
    fig.savefig(Path(results, "word_map.png"), dpi=150)

    search = json.loads(Path(results, "metrics.json").read_text())["search"]
    rows = sorted(search.items(), key=lambda r: r[1]["ndcg@10"])
    score = np.array([r[1]["ndcg@10"] for r in rows])
    ci = np.array([r[1]["ndcg@10_95ci"] for r in rows])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh([r[0] for r in rows], score, color=COLOURS[0], xerr=[score - ci[:, 0], ci[:, 1] - score], ecolor="#444")
    for y, (s, hi) in enumerate(zip(score, ci[:, 1])):
        ax.text(hi + 0.01, y, f"{s:.2f}", va="center", fontsize=9)
    ax.set(xlabel="nDCG@10 (higher is better, bars show 95% intervals)", xlim=(0, 1), title="Finding the right document")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(results, "search.png"), dpi=150)


if __name__ == "__main__":
    main()
