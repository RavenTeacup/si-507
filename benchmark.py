"""Measure real graph storage and heap versus full-sort ranking at scale."""
import argparse
import random
from statistics import median
from time import perf_counter

from dataset import InteractionGraph, read_interactions
from ranking import top_k_heap, top_k_sort
from recommender import GraphRecommender
from collections import Counter
from pathlib import Path


def storage_bytes(matrix):
    """Count CSR numeric buffers only, excluding Python object overhead."""
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def compare_ranking(scores, k=10, repeats=5):
    """Return median timing; insist that both algorithms agree exactly."""
    expected = top_k_sort(scores, k)
    if top_k_heap(scores, k) != expected:
        raise AssertionError('heap result differs from full sorting')
    times = {'sort': [], 'heap': []}
    for _ in range(repeats):
        for name, func in [('sort', top_k_sort), ('heap', top_k_heap)]:
            start = perf_counter()
            func(scores, k)
            times[name].append((perf_counter() - start) * 1000)
    return {name: median(values) for name, values in times.items()}


def main():
    """Run the real-data measurement and clearly labeled synthetic scaling."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--user', type=int, default=0)
    args = parser.parse_args()
    graph = InteractionGraph(read_interactions(Path(__file__).parent / 'data/train.txt'))
    rows, cols = graph.matrix.shape
    dense = rows * cols * graph.matrix.dtype.itemsize
    sparse = storage_bytes(graph.matrix)
    print(f'Dense int32 theoretical bytes: {dense:,}')
    print(f'CSR numeric buffer bytes: {sparse:,}')
    print(f'Dense/CSR ratio: {dense / sparse:.2f}x (excludes adjacency lists)')
    real = GraphRecommender(graph).scores(args.user)
    seen = graph.user_books.get(args.user, set())
    shared = Counter(other for seed in seen for other in graph.book_users[seed]
                     if other != args.user)
    direct_visits = sum(count * len(graph.user_books[other])
                        for other, count in shared.items())
    aggregated_visits = sum(len(graph.user_books[other]) for other in shared)
    print(f'User {args.user}: explicit path-loop book visits: {direct_visits:,}')
    print(f'User {args.user}: aggregated third-hop book visits: {aggregated_visits:,}')
    print('Source                 candidates    sort ms    heap ms')
    rng = random.Random(507)
    for label, scores in [('Real graph scores', real)] + [
            ('Synthetic ranking', {i: rng.randrange(1000000)
                                   for i in range(n)}) for n in (1000, 10000, 100000)]:
        timing = compare_ranking(scores)
        print(f'{label:22} {len(scores):10,} {timing["sort"]:10.3f} {timing["heap"]:10.3f}')


if __name__ == '__main__':
    main()
