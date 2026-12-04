"""Command-line entry point for Amazon-Book exploration and recommendation."""
import argparse
import json
from pathlib import Path

from dataset import InteractionGraph, read_interactions
from recommender import GraphRecommender, KNNRecommender
from evaluation import evaluate

ROOT = Path(__file__).resolve().parent


def main():
    """Load training data and run the selected exploration mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=ROOT / 'data/train.txt')
    parser.add_argument('--test', type=Path, default=ROOT / 'data/test.txt')
    modes = parser.add_subparsers(dest='mode')
    modes.add_parser('overview')
    search = modes.add_parser('search')
    ids = search.add_mutually_exclusive_group(required=True)
    ids.add_argument('--user', type=int)
    ids.add_argument('--book', type=int)
    rec = modes.add_parser('recommend')
    rec.add_argument('--user', type=int, required=True)
    rec.add_argument('--method', choices=['graph', 'knn'], default='graph')
    rec.add_argument('--top-k', type=int, default=10)
    ev = modes.add_parser('evaluate')
    ev.add_argument('--top-k', type=int, default=10)
    ev.add_argument('--sample', type=int, default=30)
    args = parser.parse_args()
    graph = InteractionGraph(read_interactions(args.train))
    if args.mode in (None, 'overview'):
        test = read_interactions(args.test)
        print(f'Training users: {len(graph.user_ids):,}')
        print(f'Training books: {len(graph.book_ids):,}')
        print(f'Training interactions: {graph.interaction_count:,}')
        print(f'Test interactions: {sum(map(len, test.values())):,}')
        print(f'CSR matrix shape: {graph.matrix.shape}')
        print(f'Matrix density: {graph.density:.4%}')
    elif args.mode == 'search':
        if args.user is not None:
            print('Historical books:', sorted(graph.user_books.get(args.user, set())))
        else:
            print('Interacting users:', sorted(graph.book_users.get(args.book, set())))
            print('Similar books:', KNNRecommender(graph).similar_books(args.book, 10))
    elif args.mode == 'recommend':
        if args.method == 'graph':
            model = GraphRecommender(graph)
            rows = [(b, s, model.explain(args.user, b)) for b, s in model.recommend(args.user, args.top_k)]
        else:
            rows = KNNRecommender(graph).recommend_with_evidence(args.user, args.top_k)
        if not rows:
            print('No recommendations: unknown user, empty history, or no candidates.')
        for book, score, evidence in rows:
            print(f'Book {book}: score={score:.6f}; evidence={evidence}')
    else:
        print(json.dumps(evaluate(graph, read_interactions(args.test),
                                  k=args.top_k, sample_size=args.sample), indent=2))


if __name__ == '__main__':
    main()
