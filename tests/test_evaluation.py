#!/usr/bin/env python3
"""Tests for evaluation metrics."""

import pytest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import SearchEvaluator


class MockSearchEngine:
    """Mock search engine for testing."""

    def __init__(self):
        self.video_id = "test_video"
        self.video_url = "https://youtube.com/watch?v=test"
        self.chunks = [
            {"start": 0, "end": 10, "raw_text": "chunk 0", "embed_text": "chunk 0"},
            {"start": 10, "end": 20, "raw_text": "chunk 1", "embed_text": "chunk 1"},
            {"start": 20, "end": 30, "raw_text": "chunk 2", "embed_text": "chunk 2"},
            {"start": 30, "end": 40, "raw_text": "chunk 3", "embed_text": "chunk 3"},
            {"start": 40, "end": 50, "raw_text": "chunk 4", "embed_text": "chunk 4"},
        ]

    def search(self, query, k=5):
        """Mock search that returns dummy results."""
        # Return results in order: 0, 1, 2, 3, 4
        results = []
        for i in range(min(k, len(self.chunks))):
            results.append({
                "rank": i + 1,
                "score": 1.0 - (i * 0.1),
                "chunk_index": i,
                "start": self.chunks[i]["start"],
                "end": self.chunks[i]["end"],
                "full_text": self.chunks[i]["raw_text"],
                "url": f"https://youtube.com/watch?v=test&t={int(self.chunks[i]['start'])}s"
            })
        return results


class TestPrecisionAtK:
    """Test Precision@K metric."""

    @pytest.fixture
    def evaluator(self):
        """Create evaluator with mock engine."""
        mock_engine = MockSearchEngine()
        return SearchEvaluator(mock_engine)

    def test_perfect_precision(self, evaluator):
        """Test precision when all retrieved are relevant."""
        relevant = [0, 1, 2]
        retrieved = [0, 1, 2, 3, 4]

        precision = evaluator.precision_at_k(relevant, retrieved, k=3)
        assert precision == 1.0

    def test_zero_precision(self, evaluator):
        """Test precision when no retrieved are relevant."""
        relevant = [5, 6, 7]
        retrieved = [0, 1, 2, 3, 4]

        precision = evaluator.precision_at_k(relevant, retrieved, k=3)
        assert precision == 0.0

    def test_partial_precision(self, evaluator):
        """Test precision with some relevant results."""
        relevant = [0, 2, 4]
        retrieved = [0, 1, 2, 3, 4]

        precision = evaluator.precision_at_k(relevant, retrieved, k=3)
        # Top 3 are [0, 1, 2], of which [0, 2] are relevant = 2/3
        assert precision == pytest.approx(2/3)

    def test_precision_k_zero(self, evaluator):
        """Test precision with k=0."""
        relevant = [0, 1]
        retrieved = [0, 1, 2]

        precision = evaluator.precision_at_k(relevant, retrieved, k=0)
        assert precision == 0.0

    def test_precision_empty_retrieved(self, evaluator):
        """Test precision with empty retrieved list."""
        relevant = [0, 1]
        retrieved = []

        precision = evaluator.precision_at_k(relevant, retrieved, k=3)
        assert precision == 0.0


class TestRecallAtK:
    """Test Recall@K metric."""

    @pytest.fixture
    def evaluator(self):
        """Create evaluator with mock engine."""
        mock_engine = MockSearchEngine()
        return SearchEvaluator(mock_engine)

    def test_perfect_recall(self, evaluator):
        """Test recall when all relevant are retrieved."""
        relevant = [0, 1, 2]
        retrieved = [0, 1, 2, 3, 4]

        recall = evaluator.recall_at_k(relevant, retrieved, k=3)
        assert recall == 1.0

    def test_zero_recall(self, evaluator):
        """Test recall when no relevant are retrieved."""
        relevant = [5, 6, 7]
        retrieved = [0, 1, 2, 3, 4]

        recall = evaluator.recall_at_k(relevant, retrieved, k=5)
        assert recall == 0.0

    def test_partial_recall(self, evaluator):
        """Test recall with some relevant retrieved."""
        relevant = [0, 1, 2, 3, 4, 5]
        retrieved = [0, 1, 6, 7, 8]

        recall = evaluator.recall_at_k(relevant, retrieved, k=5)
        # Found 2 out of 6 relevant = 2/6 = 1/3
        assert recall == pytest.approx(1/3)

    def test_recall_empty_relevant(self, evaluator):
        """Test recall with no relevant items."""
        relevant = []
        retrieved = [0, 1, 2]

        recall = evaluator.recall_at_k(relevant, retrieved, k=3)
        assert recall == 0.0


class TestMeanReciprocalRank:
    """Test MRR metric."""

    @pytest.fixture
    def evaluator(self):
        """Create evaluator with mock engine."""
        mock_engine = MockSearchEngine()
        return SearchEvaluator(mock_engine)

    def test_first_position_mrr(self, evaluator):
        """Test MRR when first result is relevant."""
        relevant = [0, 5, 10]
        retrieved = [0, 1, 2, 3, 4]

        mrr = evaluator.mean_reciprocal_rank(relevant, retrieved)
        assert mrr == 1.0

    def test_second_position_mrr(self, evaluator):
        """Test MRR when second result is first relevant."""
        relevant = [1, 5, 10]
        retrieved = [0, 1, 2, 3, 4]

        mrr = evaluator.mean_reciprocal_rank(relevant, retrieved)
        assert mrr == 0.5

    def test_third_position_mrr(self, evaluator):
        """Test MRR when third result is first relevant."""
        relevant = [2, 5, 10]
        retrieved = [0, 1, 2, 3, 4]

        mrr = evaluator.mean_reciprocal_rank(relevant, retrieved)
        assert mrr == pytest.approx(1/3)

    def test_no_relevant_mrr(self, evaluator):
        """Test MRR when no relevant results."""
        relevant = [10, 11, 12]
        retrieved = [0, 1, 2, 3, 4]

        mrr = evaluator.mean_reciprocal_rank(relevant, retrieved)
        assert mrr == 0.0

    def test_empty_retrieved_mrr(self, evaluator):
        """Test MRR with empty retrieved list."""
        relevant = [0, 1, 2]
        retrieved = []

        mrr = evaluator.mean_reciprocal_rank(relevant, retrieved)
        assert mrr == 0.0


class TestNDCG:
    """Test NDCG metric."""

    @pytest.fixture
    def evaluator(self):
        """Create evaluator with mock engine."""
        mock_engine = MockSearchEngine()
        return SearchEvaluator(mock_engine)

    def test_perfect_ndcg(self, evaluator):
        """Test NDCG with perfect ranking."""
        relevant = {0: 1.0, 1: 0.8, 2: 0.6}
        retrieved = [0, 1, 2]

        ndcg = evaluator.ndcg_at_k(relevant, retrieved, k=3)
        assert ndcg == pytest.approx(1.0)

    def test_reversed_ndcg(self, evaluator):
        """Test NDCG with reversed ranking."""
        relevant = {0: 1.0, 1: 0.8, 2: 0.6}
        retrieved = [2, 1, 0]

        ndcg = evaluator.ndcg_at_k(relevant, retrieved, k=3)
        # Not perfect, but not zero
        assert 0 < ndcg < 1.0

    def test_no_relevant_ndcg(self, evaluator):
        """Test NDCG with no relevant items."""
        relevant = {5: 1.0, 6: 0.8}
        retrieved = [0, 1, 2]

        ndcg = evaluator.ndcg_at_k(relevant, retrieved, k=3)
        assert ndcg == 0.0

    def test_empty_relevant_ndcg(self, evaluator):
        """Test NDCG with empty relevance."""
        relevant = {}
        retrieved = [0, 1, 2]

        ndcg = evaluator.ndcg_at_k(relevant, retrieved, k=3)
        assert ndcg == 0.0


class TestAggregateMetrics:
    """Test metric aggregation."""

    @pytest.fixture
    def evaluator(self):
        """Create evaluator with mock engine."""
        mock_engine = MockSearchEngine()
        return SearchEvaluator(mock_engine)

    def test_aggregate_metrics_calculation(self, evaluator):
        """Test that metrics are aggregated correctly."""
        metrics_list = [
            {"precision@3": 0.8, "recall@3": 0.6, "mrr": 1.0, "search_time_ms": 10},
            {"precision@3": 0.6, "recall@3": 0.4, "mrr": 0.5, "search_time_ms": 20},
            {"precision@3": 1.0, "recall@3": 0.8, "mrr": 1.0, "search_time_ms": 15},
        ]

        aggregated = evaluator._aggregate_metrics(metrics_list)

        # Check means
        assert aggregated["mean_precision@3"] == pytest.approx(0.8)
        assert aggregated["mean_recall@3"] == pytest.approx(0.6)
        assert aggregated["mean_mrr"] == pytest.approx(5/6)
        assert aggregated["mean_search_time_ms"] == pytest.approx(15.0)

        # Check that std is also calculated
        assert "std_precision@3" in aggregated
        assert "std_recall@3" in aggregated

    def test_aggregate_empty_list(self, evaluator):
        """Test aggregation with empty metrics list."""
        aggregated = evaluator._aggregate_metrics([])
        assert aggregated == {}


class TestEvaluationIntegration:
    """Integration tests for evaluation workflow."""

    @pytest.fixture
    def evaluator(self):
        """Create evaluator with mock engine."""
        mock_engine = MockSearchEngine()
        return SearchEvaluator(mock_engine)

    def test_evaluate_query_structure(self, evaluator):
        """Test that evaluate_query returns proper structure."""
        metrics = evaluator.evaluate_query(
            query="test query",
            relevant_chunks=[0, 1, 2],
            k_values=[1, 3, 5]
        )

        # Check all expected keys are present
        assert "query" in metrics
        assert "search_time_ms" in metrics
        assert "num_results" in metrics
        assert "precision@1" in metrics
        assert "precision@3" in metrics
        assert "precision@5" in metrics
        assert "recall@1" in metrics
        assert "recall@3" in metrics
        assert "recall@5" in metrics
        assert "mrr" in metrics

        # Check value types
        assert isinstance(metrics["search_time_ms"], float)
        assert metrics["search_time_ms"] >= 0
        assert isinstance(metrics["num_results"], int)
        assert metrics["num_results"] >= 0

    def test_evaluate_query_metric_ranges(self, evaluator):
        """Test that metrics are in valid ranges."""
        metrics = evaluator.evaluate_query(
            query="test",
            relevant_chunks=[0, 1],
            k_values=[3]
        )

        # All metrics should be between 0 and 1
        assert 0 <= metrics["precision@3"] <= 1
        assert 0 <= metrics["recall@3"] <= 1
        assert 0 <= metrics["mrr"] <= 1
