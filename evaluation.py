#!/usr/bin/env python3
"""
Evaluation Framework for Japanese YouTube Search

This module provides tools for evaluating search quality through:
- Precision@K, Recall@K, MRR (Mean Reciprocal Rank)
- Performance benchmarking
- Relevance scoring
"""

import time
import json
import numpy as np
from typing import List, Dict
from datetime import datetime
from youtube_search import JapaneseYouTubeSearch


class SearchEvaluator:
    """Evaluate search engine performance with multiple metrics."""

    def __init__(self, search_engine: JapaneseYouTubeSearch):
        """
        Initialize evaluator with a search engine instance.

        Args:
            search_engine: Initialized JapaneseYouTubeSearch instance
        """
        self.engine = search_engine
        self.results_log = []

    def precision_at_k(self, relevant_chunks: List[int], retrieved_chunks: List[int], k: int) -> float:
        """
        Calculate Precision@K - what fraction of top K results are relevant.

        Args:
            relevant_chunks: List of chunk indices that are actually relevant
            retrieved_chunks: List of chunk indices returned by search (ordered by rank)
            k: Number of top results to consider

        Returns:
            Precision@K score (0.0 to 1.0)
        """
        if k == 0 or len(retrieved_chunks) == 0:
            return 0.0

        top_k = retrieved_chunks[:k]
        relevant_in_top_k = len(set(top_k) & set(relevant_chunks))

        return relevant_in_top_k / k

    def recall_at_k(self, relevant_chunks: List[int], retrieved_chunks: List[int], k: int) -> float:
        """
        Calculate Recall@K - what fraction of relevant items were retrieved in top K.

        Args:
            relevant_chunks: List of chunk indices that are actually relevant
            retrieved_chunks: List of chunk indices returned by search (ordered by rank)
            k: Number of top results to consider

        Returns:
            Recall@K score (0.0 to 1.0)
        """
        if len(relevant_chunks) == 0:
            return 0.0

        top_k = retrieved_chunks[:k]
        relevant_in_top_k = len(set(top_k) & set(relevant_chunks))

        return relevant_in_top_k / len(relevant_chunks)

    def mean_reciprocal_rank(self, relevant_chunks: List[int], retrieved_chunks: List[int]) -> float:
        """
        Calculate Mean Reciprocal Rank (MRR).

        MRR measures where the first relevant result appears.
        Score = 1/rank of first relevant item.

        Args:
            relevant_chunks: List of chunk indices that are actually relevant
            retrieved_chunks: List of chunk indices returned by search (ordered by rank)

        Returns:
            MRR score (0.0 to 1.0)
        """
        for rank, chunk_idx in enumerate(retrieved_chunks, start=1):
            if chunk_idx in relevant_chunks:
                return 1.0 / rank

        return 0.0

    def ndcg_at_k(self, relevant_chunks: Dict[int, float], retrieved_chunks: List[int], k: int) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain (NDCG@K).

        Accounts for graded relevance (not just binary relevant/not-relevant).

        Args:
            relevant_chunks: Dict mapping chunk_idx -> relevance_score (0.0-1.0)
            retrieved_chunks: List of chunk indices returned by search
            k: Number of top results to consider

        Returns:
            NDCG@K score (0.0 to 1.0)
        """
        def dcg(relevances):
            """Calculate DCG."""
            return sum(rel / np.log2(idx + 2) for idx, rel in enumerate(relevances))

        # Get relevance scores for retrieved items
        retrieved_relevances = [relevant_chunks.get(idx, 0.0) for idx in retrieved_chunks[:k]]

        # Calculate ideal DCG (best possible ordering)
        ideal_relevances = sorted(relevant_chunks.values(), reverse=True)[:k]

        if sum(ideal_relevances) == 0:
            return 0.0

        return dcg(retrieved_relevances) / dcg(ideal_relevances)

    def evaluate_query(
        self,
        query: str,
        relevant_chunks: List[int],
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict[str, float]:
        """
        Evaluate a single query with multiple metrics.

        Args:
            query: Search query text
            relevant_chunks: Ground truth relevant chunk indices
            k_values: List of K values to evaluate

        Returns:
            Dict of metric_name -> score
        """
        # Measure search time
        start_time = time.time()
        results = self.engine.search(query, k=max(k_values))
        search_time = time.time() - start_time

        # Extract chunk indices from results
        retrieved_chunks = [result["chunk_index"] for result in results]

        # Calculate metrics
        metrics = {
            "query": query,
            "search_time_ms": search_time * 1000,
            "num_results": len(results),
        }

        # Calculate Precision@K, Recall@K for each K
        for k in k_values:
            metrics[f"precision@{k}"] = self.precision_at_k(relevant_chunks, retrieved_chunks, k)
            metrics[f"recall@{k}"] = self.recall_at_k(relevant_chunks, retrieved_chunks, k)

        # Calculate MRR
        metrics["mrr"] = self.mean_reciprocal_rank(relevant_chunks, retrieved_chunks)

        # Log results
        self.results_log.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "metrics": metrics,
            "retrieved_chunks": retrieved_chunks[:10],  # Top 10 only
            "relevant_chunks": relevant_chunks
        })

        return metrics

    def evaluate_test_set(self, test_queries: List[Dict]) -> Dict[str, float]:
        """
        Evaluate on a test set of queries.

        Args:
            test_queries: List of dicts with 'query' and 'relevant_chunks' keys
                Example: [
                    {"query": "愛羅大丈夫", "relevant_chunks": [10, 15, 20]},
                    {"query": "前回のゲスト", "relevant_chunks": [1, 2]}
                ]

        Returns:
            Aggregated metrics across all queries
        """
        all_metrics = []

        print(f"\nEvaluating {len(test_queries)} test queries...\n")

        for i, test_case in enumerate(test_queries, 1):
            query = test_case["query"]
            relevant_chunks = test_case["relevant_chunks"]

            print(f"[{i}/{len(test_queries)}] Evaluating: {query}")

            metrics = self.evaluate_query(query, relevant_chunks)
            all_metrics.append(metrics)

            # Print individual results
            print(f"  P@3: {metrics['precision@3']:.3f} | "
                  f"R@3: {metrics['recall@3']:.3f} | "
                  f"MRR: {metrics['mrr']:.3f} | "
                  f"Time: {metrics['search_time_ms']:.1f}ms\n")

        # Aggregate metrics
        aggregated = self._aggregate_metrics(all_metrics)

        return aggregated

    def _aggregate_metrics(self, all_metrics: List[Dict]) -> Dict[str, float]:
        """Aggregate metrics across multiple queries."""
        if not all_metrics:
            return {}

        aggregated = {}

        # Get all metric keys (excluding query and non-numeric fields)
        numeric_keys = [k for k in all_metrics[0].keys()
                       if k not in ['query'] and isinstance(all_metrics[0][k], (int, float))]

        # Calculate mean for each metric
        for key in numeric_keys:
            values = [m[key] for m in all_metrics if key in m]
            aggregated[f"mean_{key}"] = np.mean(values)
            aggregated[f"std_{key}"] = np.std(values)

        return aggregated

    def benchmark_performance(self, num_queries: int = 100) -> Dict[str, float]:
        """
        Benchmark search performance with random queries.

        Args:
            num_queries: Number of search queries to benchmark

        Returns:
            Performance statistics
        """
        if not self.engine.chunks:
            raise ValueError("No chunks loaded. Load a video first.")

        print(f"\nRunning performance benchmark with {num_queries} queries...")

        # Generate random queries from chunk text
        import random
        query_times = []

        for i in range(num_queries):
            # Sample a random chunk and take first few words as query
            chunk = random.choice(self.engine.chunks)
            words = chunk["raw_text"].split()[:5]
            query = " ".join(words)

            # Measure search time
            start = time.time()
            self.engine.search(query, k=5)
            elapsed = (time.time() - start) * 1000  # Convert to ms
            query_times.append(elapsed)

            if (i + 1) % 10 == 0:
                print(f"  Completed {i + 1}/{num_queries} queries...")

        # Calculate statistics
        stats = {
            "num_queries": num_queries,
            "mean_latency_ms": np.mean(query_times),
            "median_latency_ms": np.median(query_times),
            "p95_latency_ms": np.percentile(query_times, 95),
            "p99_latency_ms": np.percentile(query_times, 99),
            "min_latency_ms": np.min(query_times),
            "max_latency_ms": np.max(query_times),
            "std_latency_ms": np.std(query_times),
        }

        print("\nPerformance Benchmark Results:")
        print(f"  Mean latency: {stats['mean_latency_ms']:.2f}ms")
        print(f"  Median latency: {stats['median_latency_ms']:.2f}ms")
        print(f"  P95 latency: {stats['p95_latency_ms']:.2f}ms")
        print(f"  P99 latency: {stats['p99_latency_ms']:.2f}ms")

        return stats

    def save_evaluation_report(self, filename: str = "evaluation_report.json"):
        """Save evaluation results to JSON file."""
        report = {
            "timestamp": datetime.now().isoformat(),
            "video_id": self.engine.video_id,
            "video_url": self.engine.video_url,
            "num_chunks": len(self.engine.chunks),
            "evaluation_log": self.results_log
        }

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"\nEvaluation report saved to: {filename}")


def create_sample_test_set(video_id: str = "3d1FRH7A8hI") -> List[Dict]:
    """
    Create a sample test set for the DanDaDan podcast video.

    In production, you'd create this by:
    1. Manual labeling (experts mark relevant chunks)
    2. User feedback (click data, dwell time)
    3. Crowdsourcing (MTurk, etc.)

    Returns:
        List of test queries with ground truth
    """
    # Example test set - you would expand this with real labels
    test_set = [
        {
            "query": "前回のゲスト",
            "relevant_chunks": [1, 2, 3],  # Chunks discussing previous guests
            "description": "Query about previous episode guests"
        },
        {
            "query": "3期について",
            "relevant_chunks": [45, 46, 79],  # Chunks mentioning season 3
            "description": "Query about season 3 announcement"
        },
        {
            "query": "アイラ爆発",
            "relevant_chunks": [30, 31, 32],  # Chunks about Aira explosion scene
            "description": "Query about Aira explosion scene"
        },
        {
            "query": "花江さん",
            "relevant_chunks": [0, 1, 15, 20],  # Chunks mentioning Hanae
            "description": "Query about voice actor Hanae"
        },
    ]

    return test_set


def main():
    """Demo: Run evaluation on a YouTube video."""
    print("="*80)
    print("Japanese YouTube Search - Evaluation Framework Demo")
    print("="*80)

    # Initialize search engine
    print("\nInitializing search engine...")
    engine = JapaneseYouTubeSearch()

    # Load video
    video_url = "https://www.youtube.com/watch?v=3d1FRH7A8hI"
    print(f"\nLoading video: {video_url}")
    engine.fetch_and_process_transcript(video_url)
    engine.build_index()

    # Initialize evaluator
    evaluator = SearchEvaluator(engine)

    # Create test set
    test_queries = create_sample_test_set()

    # Run evaluation
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)

    results = evaluator.evaluate_test_set(test_queries)

    print("\n" + "="*80)
    print("AGGREGATED METRICS")
    print("="*80)
    for metric, value in results.items():
        print(f"{metric:30s}: {value:.4f}")

    # Run performance benchmark
    print("\n" + "="*80)
    print("PERFORMANCE BENCHMARK")
    print("="*80)

    perf_stats = evaluator.benchmark_performance(num_queries=50)

    # Save report
    evaluator.save_evaluation_report()

    print("\n" + "="*80)
    print("Evaluation complete!")
    print("="*80)


if __name__ == "__main__":
    main()
