"""Discriminating tests for graph path multiplicity, cosine KNN and ranking."""
from math import sqrt
import random
import pytest
from dataset import InteractionGraph
from recommender import GraphRecommender, KNNRecommender
from ranking import top_k_heap, top_k_sort


def fixture_graph():
    """Two shared seeds, repeated paths and a disconnected book."""
    return InteractionGraph({0: {10, 11}, 1: {10, 11, 12},
                             2: {10, 12, 13}, 3: {11, 13}, 4: {99}})


def test_graph_counts_paths_not_just_distinct_users():
    model = GraphRecommender(fixture_graph())
    assert model.recommend(0, 10) == [(12, 3), (13, 2)]
    assert model.explain(0, 12) == [(10, 1), (10, 2), (11, 1)]
    assert model.explain(0, 10) == []
    assert model.explain(0, 12, 1) == [(10, 1)]


def test_graph_against_exhaustive_reference():
    graph = fixture_graph()
    model = GraphRecommender(graph)
    for user, seen in graph.user_books.items():
        expected = {}
        for candidate in graph.book_ids:
            if candidate not in seen:
                count = sum(seed in history and candidate in history
                            for seed in seen for other, history in graph.user_books.items()
                            if other != user)
                if count:
                    expected[candidate] = count
        assert model.scores(user) == expected


def test_knn_matches_independent_set_cosine():
    graph = fixture_graph()
    model = KNNRecommender(graph, neighbors=2)
    for book, users in graph.book_users.items():
        expected = {other: len(users & others) / sqrt(len(users) * len(others))
                    for other, others in graph.book_users.items()
                    if book != other and users & others}
        assert model.similar_books(book) == top_k_sort(expected, 2)
    # Book 12 has higher normalized overlap than book 11.
    assert model.similar_books(10) == [(12, 2/sqrt(6)), (11, 2/3)]
    rows = model.recommend_with_evidence(0, 10)
    assert all(book not in {10, 11, 99} for book, _, _ in rows)
    assert all(score == pytest.approx(sum(s for _, s in evidence)) for _, score, evidence in rows)


def test_cold_start_and_isolated_book():
    graph = fixture_graph()
    for model in [GraphRecommender(graph), KNNRecommender(graph)]:
        assert model.recommend(999, 5) == []
        assert model.recommend(4, 5) == []
        with pytest.raises(ValueError):
            model.recommend(0, 0)
    assert KNNRecommender(graph).similar_books(99) == []
    assert KNNRecommender(graph).similar_books(999) == []


@pytest.mark.parametrize('k', [1, 2, 5, 100])
def test_heap_ties_and_reference(k):
    rng = random.Random(507)
    scores = {i: rng.randrange(5) for i in reversed(range(50))}
    assert top_k_heap(scores, k) == top_k_sort(scores, k)
    assert top_k_heap({9: 1, 3: 1}, 1) == [(3, 1)]
    assert top_k_heap({}, k) == []
