#Load Amazon-Book interaction lists and construct a sparse bipartite graph.
from pathlib import Path

from scipy.sparse import csr_matrix


def read_interactions(path):
#Return user IDs mapped to sets of book IDs; merge repeated records.
    user_books = {}
    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                user, *books = map(int, line.split())
            except ValueError as exc:
                raise ValueError(f"{path}: invalid ID on line {line_number}") from exc
            if user < 0 or any(book < 0 for book in books):
                raise ValueError(f"{path}: negative ID on line {line_number}")
            user_books.setdefault(user, set()).update(books)
    return user_books


class InteractionGraph:
    """Sparse undirected user-book graph constructed from training data.

    Invariants: user and book IDs belong to separate namespaces. 
    Each uniqueinteraction occurs once in user_books and once in book_users. 
    Matrix rows represent sorted user IDs; columns represent sorted book IDs. 
    Every stored matrix value is 1, and no unobserved interaction is stored.
    """

    def __init__(self, interactions):
        self.user_books = {user: set(books) for user, books in interactions.items()}
        self.book_users = {}
        for user, books in self.user_books.items():
            for book in books:
                self.book_users.setdefault(book, set()).add(user)
        self.user_ids = sorted(self.user_books)
        self.book_ids = sorted(self.book_users)
        self.user_index = {user: i for i, user in enumerate(self.user_ids)}
        self.book_index = {book: i for i, book in enumerate(self.book_ids)}
        rows, cols = [], []
        for user, books in self.user_books.items():
            for book in books:
                rows.append(self.user_index[user])
                cols.append(self.book_index[book])
        self.matrix = csr_matrix(
            ([1] * len(rows), (rows, cols)),
            shape=(len(self.user_ids), len(self.book_ids)),
            dtype="int32",
        )

    @property
    def interaction_count(self):
        """Return the number of distinct user-book edges."""
        return self.matrix.nnz

    @property
    def density(self):
        """Return the proportion of possible user-book edges that exist."""
        users, books = self.matrix.shape
        return self.interaction_count / (users * books) if users and books else 0.0
