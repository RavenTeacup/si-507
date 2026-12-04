"""Deterministic top-K ranking by score, then ascending book ID."""
import heapq


def top_k_sort(scores, k):
    """Reference implementation: sort every (book, score) pair."""
    if k < 1:
        raise ValueError('k must be positive')
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]


def top_k_heap(scores, k):
    """Keep at most k pairs; the root is the worst retained candidate."""
    if k < 1:
        raise ValueError('k must be positive')
    heap = []
    for book, score in scores.items():
        entry = (score, -book)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    return [(-neg_book, score) for score, neg_book in sorted(heap, reverse=True)]
