"""Training-free graph traversal and exact item-based cosine KNN."""
from collections import Counter, defaultdict
from math import sqrt

from ranking import top_k_heap


class GraphRecommender:
    """Score unseen books by the number of three-edge paths from a user.

    Invariants: only training edges are used; already-seen books are excluded;
    positive scores count all distinct (seed book, other user) paths.
    """

    def __init__(self, graph):
        self.graph = graph

    def scores(self, user):
        """Aggregate paths through shared users, preserving multiplicity."""
        seen = self.graph.user_books.get(user, set())
        shared = Counter()
        for seed in seen:
            for other in self.graph.book_users[seed]:
                if other != user:
                    shared[other] += 1
        scores = Counter()
        for other, count in shared.items():
            for book in self.graph.user_books[other]:
                if book not in seen:
                    scores[book] += count
        return dict(scores)

    def recommend(self, user, k=10):
        """Return up to k ranked (book, path count) pairs."""
        return top_k_heap(self.scores(user), k)

    def explain(self, user, book, limit=5):
        """Return up to limit deterministic (seed book, other user) witnesses."""
        if limit < 1:
            raise ValueError('limit must be positive')
        seen = self.graph.user_books.get(user, set())
        if book in seen:
            return []
        paths = []
        for seed in sorted(seen):
            for other in sorted(self.graph.book_users[seed] &
                                self.graph.book_users.get(book, set())):
                if other != user:
                    paths.append((seed, other))
                    if len(paths) == limit:
                        return paths
        return paths


class KNNRecommender:
    """Exact positive cosine neighbors of each historical book, using CSR.

    Invariants: all vectors are binary training interactions; self-neighbors
    and zero-similarity neighbors are excluded. Each seed contributes its top
    `neighbors` other books, ties resolved by ascending book ID. Seen books
    never appear in the final recommendations. Treat the graph as read-only.
    """

    def __init__(self, graph, neighbors=20):
        if neighbors < 1:
            raise ValueError('neighbors must be positive')
        self.graph = graph
        self.neighbors = neighbors
        self.item_user = graph.matrix.T.tocsr()
        self.degree = {book: len(users) for book, users in graph.book_users.items()}

    def similar_books(self, book, k=None):
        """Return exact top cosine neighbors, with no dense similarity matrix."""
        k = self.neighbors if k is None else k
        if k < 1:
            raise ValueError('k must be positive')
        if book not in self.graph.book_index:
            return []
        row = self.item_user[self.graph.book_index[book]]
        common = (row @ self.graph.matrix).tocsr()
        scores = {}
        for col, count in zip(common.indices, common.data):
            other = self.graph.book_ids[col]
            if other != book and count > 0:
                scores[other] = int(count) / sqrt(self.degree[book] * self.degree[other])
        return top_k_heap(scores, k)

    def _aggregate(self, user):
        """Return candidate scores and their contributing (seed, cosine) pairs."""
        seen = self.graph.user_books.get(user, set())
        scores = defaultdict(float)
        evidence = defaultdict(list)
        for seed in sorted(seen):
            for book, similarity in self.similar_books(seed):
                if book not in seen:
                    scores[book] += similarity
                    evidence[book].append((seed, similarity))
        return dict(scores), dict(evidence)

    def scores(self, user):
        """Sum positive similarities from the user's historical books."""
        return self._aggregate(user)[0]

    def recommend(self, user, k=10):
        """Return up to k ranked (book, summed cosine) pairs."""
        return top_k_heap(self.scores(user), k)

    def explain(self, user, book):
        """Return contributing seed books and similarities for a candidate."""
        return self._aggregate(user)[1].get(book, [])

    def recommend_with_evidence(self, user, k=10):
        """Compute recommendations and explanations in a single pass."""
        scores, evidence = self._aggregate(user)
        ranked = top_k_heap(scores, k)
        return [(book, score, evidence[book]) for book, score in ranked]
