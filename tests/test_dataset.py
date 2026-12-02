"""Initial checks of the sparse graph contract."""
from dataset import InteractionGraph, read_interactions


def test_duplicate_edges_and_separate_namespaces(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("2 2 9 9\n2 9\n7 2\n", encoding="utf-8")
    graph = InteractionGraph(read_interactions(path))
    assert graph.user_books == {2: {2, 9}, 7: {2}}
    assert graph.book_users == {2: {2, 7}, 9: {2}}
    assert graph.interaction_count == 3
    assert graph.matrix.toarray().tolist() == [[1, 1], [1, 0]]


def test_empty_graph():
    graph = InteractionGraph({})
    assert graph.matrix.shape == (0, 0)
    assert graph.density == 0
