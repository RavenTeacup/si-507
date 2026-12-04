"""Offline evaluation on a reproducible sample of held-out users."""
import random
from math import log2
from statistics import mean
from time import perf_counter

from recommender import GraphRecommender, KNNRecommender


def metrics_at_k(recommendations, relevant, k):
    """Binary Precision, Recall and NDCG; missing ranks count as misses."""
    if k < 1:
        raise ValueError('k must be positive')
    if len(recommendations) != len(set(recommendations)):
        raise ValueError('recommendations must be unique')
    hits = [int(book in relevant) for book in recommendations[:k]]
    dcg = sum(hit / log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / log2(rank + 2) for rank in range(min(k, len(relevant))))
    return {
        'precision': sum(hits) / k,
        'recall': sum(hits) / len(relevant) if relevant else 0.0,
        'ndcg': dcg / ideal if ideal else 0.0,
    }


def evaluate(graph, test, k=10, sample_size=30, seed=507, neighbors=20):
    """Compare both methods on identical users; no training or tuning on test.

    Skip empty test histories and users without a nonempty training history.
    Test-only books remain relevant (and may lower attainable recall).
    Reject train/test leakage. sample_size=None means all eligible users.
    """
    if k < 1 or neighbors < 1 or (sample_size is not None and sample_size < 1):
        raise ValueError('k, neighbors and sample size must be positive')
    if any(books & graph.user_books.get(user, set()) for user, books in test.items()):
        raise ValueError('training and test interactions overlap')
    eligible = sorted(user for user, books in test.items()
                      if books and graph.user_books.get(user))
    if not eligible:
        raise ValueError('no eligible test users')
    users = (sorted(random.Random(seed).sample(eligible, min(sample_size, len(eligible))))
             if sample_size is not None else eligible)
    results = []
    for name, model in [('Graph', GraphRecommender(graph)),
                        ('KNN', KNNRecommender(graph, neighbors))]:
        measures, times, lengths = [], [], []
        catalog = set()
        for user in users:
            start = perf_counter()
            ranked = model.recommend(user, k)
            times.append(perf_counter() - start)
            books = [book for book, _ in ranked]
            if (len(books) > k or len(set(books)) != len(books)
                    or set(books) & graph.user_books[user]
                    or not set(books) <= graph.book_users.keys()):
                raise AssertionError('recommendation contract violated')
            measures.append(metrics_at_k(books, test[user], k))
            lengths.append(len(books))
            catalog.update(books)
        results.append({'method': name, 'users': len(users),
                        **{key: mean(m[key] for m in measures) for key in measures[0]},
                        'mean_returned': mean(lengths),
                        'catalog_coverage': len(catalog) / len(graph.book_ids),
                        'mean_ms': 1000 * mean(times)})
    return {'k': k, 'neighbors': neighbors, 'seed': seed,
            'eligible_users': len(eligible), 'excluded_users': len(test) - len(eligible),
            'sample_users': users, 'results': results}
