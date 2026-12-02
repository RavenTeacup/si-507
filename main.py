"""Part 1 check-in: load the data, construct the graph and report its size."""
import argparse
from pathlib import Path

from dataset import InteractionGraph, read_interactions

ROOT = Path(__file__).resolve().parent


def main():
    """Load training and held-out interactions and print verifiable counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/train.txt")
    parser.add_argument("--test", type=Path, default=ROOT / "data/test.txt")
    args = parser.parse_args()
    graph = InteractionGraph(read_interactions(args.train))
    test = read_interactions(args.test)
    held_out_count = sum(len(books) for books in test.values())
    overlap = sum(len(books & graph.user_books.get(user, set()))
                  for user, books in test.items())
    print(f"Training users: {len(graph.user_ids):,}")
    print(f"Training books: {len(graph.book_ids):,}")
    print(f"Training interactions: {graph.interaction_count:,}")
    print(f"Test interactions: {held_out_count:,}")
    print(f"Total interactions: {graph.interaction_count + held_out_count:,}")
    print(f"CSR matrix shape: {graph.matrix.shape}")
    print(f"CSR nonzero entries: {graph.matrix.nnz:,}")
    print(f"Matrix density: {graph.density:.4%}")
    print(f"Train/test overlapping interactions: {overlap:,}")
    print(f"Test-only users: {len(test.keys() - graph.user_books.keys()):,}")
    print("Data loading and sparse graph construction completed.")


if __name__ == "__main__":
    main()
