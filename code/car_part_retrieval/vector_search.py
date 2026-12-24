"""FAISS: exact search for the most similar vectors. Both branches use it: photos (CLIP) and texts (BGE-M3).

Every vector has length 1, so the inner product is the cosine similarity: 1.0 means the same direction.
"""
import faiss
import numpy as np


class VectorIndex:
    """Vectors, each with a name: the part type of a photo, or the place of a part in the catalogue."""

    def __init__(self, vectors, names):
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.names = np.asarray(names)
        if len(self.names) != len(vectors):
            raise ValueError(f"{len(vectors)} vectors but {len(self.names)} names")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def __len__(self):
        return self.index.ntotal

    def nearest(self, vector, k=5):
        """[(name, similarity)] of the k most similar vectors, best first."""
        scores, rows = self.index.search(_query(vector), min(k, len(self)))
        return list(zip(self.names[rows[0]].tolist(), scores[0].tolist(), strict=True))

    def similarity(self, vector, rows):
        """The similarity to each of these rows, in the order of the rows."""
        rows = np.asarray(rows, dtype="int64")
        if not len(rows):
            return np.zeros(0, dtype="float32")
        only = faiss.SearchParameters(sel=faiss.IDSelectorBatch(rows))
        scores, found = self.index.search(_query(vector), len(rows), params=only)
        place = np.argsort(found[0])
        return scores[0][place][np.searchsorted(found[0][place], rows)]


def _query(vector):
    return np.ascontiguousarray(np.asarray(vector, dtype="float32").reshape(1, -1))
