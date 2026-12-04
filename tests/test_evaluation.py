"""Check metric arithmetic and the held-out evaluation protocol."""
import pytest
from math import log2
from dataset import InteractionGraph
from evaluation import metrics_at_k, evaluate
from benchmark import storage_bytes, compare_ranking


def test_metrics_known_answer():
    result = metrics_at_k([12, 13], {12, 99}, 3)
    assert result['precision'] == pytest.approx(1/3)
    assert result['recall'] == 0.5
    assert result['ndcg'] == pytest.approx(1/(1 + 1/log2(3)))
    assert metrics_at_k([], {12}, 3) == {'precision': 0, 'recall': 0, 'ndcg': 0}
    with pytest.raises(ValueError):
        metrics_at_k([12, 12], {12}, 3)


def test_evaluation_excludes_cold_users_and_prevents_leakage():
    graph = InteractionGraph({0: {10}, 1: {10, 12}, 2: set()})
    report = evaluate(graph, {0: {12, 99}, 2: {12}, 9: {12}}, k=1)
    assert report['sample_users'] == [0]
    assert report['excluded_users'] == 2
    for row in report['results']:
        assert row['precision'] == 1
        assert row['recall'] == 0.5
    with pytest.raises(ValueError, match='overlap'):
        evaluate(graph, {0: {10}})


def test_sparse_storage_scales_with_edges():
    graph = InteractionGraph({i: {i} for i in range(1000)})
    assert graph.matrix.nnz == 1000
    assert storage_bytes(graph.matrix) < 20000
    assert storage_bytes(graph.matrix) < graph.matrix.shape[0] * graph.matrix.shape[1] * 4 / 100


def test_benchmark_agrees():
    assert set(compare_ranking({i: i % 4 for i in range(1000)}, repeats=1)) == {'sort', 'heap'}
