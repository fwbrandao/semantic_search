from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA


SEED_ITEMS: List[Tuple[str, str]] = [
    ("king", "royalty"),
    ("queen", "royalty"),
    ("man", "people"),
    ("woman", "people"),
    ("men", "people"),
    ("alice", "names"),
    ("romeo", "names"),
    ("apple", "food"),
    ("fruit", "food"),
    ("pizza", "food"),
    ("car", "vehicles"),
    ("automobile", "vehicles"),
    ("cellphone", "tech"),
    ("london", "places"),
    ("madrid", "places"),
    ("italy", "places"),
    ("rain", "weather"),
    ("nice sunny day", "weather"),
    ("Her daughter brightened the gloomy day", "sentences"),
    ("He spoke softly in class", "sentences"),
    ("He whispered quietly during class", "sentences"),
]


CATEGORY_COLORS = {
    "royalty": "#fbbf24",
    "people": "#fb7185",
    "names": "#c4b5fd",
    "food": "#34d399",
    "vehicles": "#38bdf8",
    "tech": "#a68cff",
    "places": "#f472b6",
    "weather": "#00f5f5",
    "sentences": "#ff51fa",
    "custom": "#e7e2ff",
    "query": "#ffffff",
}


MAX_PCA_DIMS = 3


@dataclass
class Item:
    text: str
    category: str
    vector: np.ndarray
    xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Hit:
    rank: int
    text: str
    category: str
    similarity: float


@dataclass
class SemanticSpace:
    items: List[Item] = field(default_factory=list)
    _pca: Optional[PCA] = field(default=None, init=False, repr=False)
    _ef: object = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        from chromadb.utils import embedding_functions

        self._ef = embedding_functions.DefaultEmbeddingFunction()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        raw = self._ef(list(texts))
        return np.asarray(raw, dtype=np.float64)

    def add(self, text: str, category: str = "custom") -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        if any(item.text.lower() == cleaned.lower() for item in self.items):
            return
        vec = self.embed([cleaned])[0]
        self.items.append(Item(text=cleaned, category=category, vector=vec))
        self.refit()

    def remove(self, text: str) -> None:
        self.items = [item for item in self.items if item.text != text]
        self.refit()

    def seed(self, pairs: Sequence[Tuple[str, str]] = SEED_ITEMS) -> None:
        texts = [text for text, _ in pairs]
        vectors = self.embed(texts)
        self.items = [
            Item(text=text, category=category, vector=vectors[i])
            for i, (text, category) in enumerate(pairs)
        ]
        self.refit()

    def matrix(self) -> np.ndarray:
        if not self.items:
            return np.zeros((0, 0), dtype=np.float64)
        return np.vstack([item.vector for item in self.items])

    def refit(self) -> None:
        n = len(self.items)
        if n == 0:
            self._pca = None
            return
        X = self.matrix()
        n_components = min(MAX_PCA_DIMS, n, X.shape[1])
        if n_components < 2:
            self._pca = None
            for item in self.items:
                item.xyz = (0.0, 0.0, 0.0)
            return
        self._pca = PCA(n_components=n_components, random_state=0)
        coords = self._pca.fit_transform(X)
        for item, row in zip(self.items, coords):
            padded = list(map(float, row)) + [0.0, 0.0, 0.0]
            item.xyz = (padded[0], padded[1], padded[2])

    def project(self, text: str) -> Optional[Tuple[float, float, float]]:
        if self._pca is None:
            return None
        vec = self.embed([text.strip()])[0]
        row = self._pca.transform(vec.reshape(1, -1))[0]
        padded = list(map(float, row)) + [0.0, 0.0, 0.0]
        return padded[0], padded[1], padded[2]

    def search(self, query: str, top_k: int = 5) -> List[Hit]:
        q = query.strip()
        if not q or not self.items:
            return []
        qv = self.embed([q])[0]
        X = self.matrix()
        qn = np.linalg.norm(qv)
        xn = np.linalg.norm(X, axis=1)
        denom = np.clip(xn * qn, 1e-12, None)
        sims = (X @ qv) / denom
        order = np.argsort(-sims)
        hits: List[Hit] = []
        for rank, idx in enumerate(order[: max(1, top_k)], start=1):
            item = self.items[int(idx)]
            hits.append(
                Hit(
                    rank=rank,
                    text=item.text,
                    category=item.category,
                    similarity=round(float(sims[int(idx)]), 3),
                )
            )
        return hits

    def explained_variance(self) -> Tuple[float, ...]:
        if self._pca is None or self._pca.explained_variance_ratio_ is None:
            return (0.0,)
        return tuple(round(float(r), 3) for r in self._pca.explained_variance_ratio_)
