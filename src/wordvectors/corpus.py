"""Text and search pairs taken from the documentation of installed Python packages.

Each docstring gives one search pair: the summary line is the query, the rest is the document.
Source files are split into train and test, so no test docstring is seen in training.
"""
import ast
import hashlib
import importlib.util
import re
from collections import Counter
from pathlib import Path

PACKAGES = ("numpy", "scipy", "sklearn", "pandas", "matplotlib")
WORD = re.compile(r"[a-z]+")


def tokenize(text):
    return WORD.findall(text.lower())


def _docstrings(package):
    spec = importlib.util.find_spec(package)
    if spec is None:
        raise SystemExit(f"{package} is not installed. Run: pip install -e .[corpus]")
    root = Path(spec.origin).parent
    for path in sorted(root.rglob("*.py")):
        name = path.relative_to(root.parent).as_posix()
        if "/tests/" in name:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)):
                doc = ast.get_docstring(node)
                if doc:
                    yield name, doc


def load(packages=PACKAGES):
    """Return {"train": [(query_tokens, document_tokens)], "test": [...]}."""
    splits, seen_queries, seen_bodies = {"train": [], "test": []}, set(), set()
    for package in packages:
        for name, doc in _docstrings(package):
            summary, _, body = doc.partition("\n\n")
            body = "\n".join(line for line in body.splitlines() if not line.strip().startswith((">>>", "...")))
            query, document = tuple(tokenize(summary)), tuple(tokenize(body))
            if not 3 <= len(query) <= 40 or len(document) < 20:
                continue
            if query in seen_queries or document in seen_bodies:  # repeated text would make answers ambiguous
                continue
            seen_queries.add(query), seen_bodies.add(document)
            test = int(hashlib.md5(name.encode()).hexdigest(), 16) % 5 == 0
            splits["test" if test else "train"].append((list(query), list(document)))
    return splits


class Vocab:
    def __init__(self, texts, min_count=5):
        counts = Counter(w for t in texts for w in t)
        self.words = [w for w, c in counts.most_common() if c >= min_count]
        self.index = {w: i for i, w in enumerate(self.words)}
        self.counts = [counts[w] for w in self.words]

    def __len__(self):
        return len(self.words)

    def encode(self, tokens):
        return [self.index[t] for t in tokens if t in self.index]
