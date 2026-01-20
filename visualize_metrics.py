#!/usr/bin/env python3
"""
Visualization for Search Evaluation Metrics

Creates charts and graphs to visualize:
- Precision/Recall curves
- Latency distributions
- Model comparisons
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List


def load_evaluation_report(filename: str = "evaluation_report.json") -> Dict:
    """Load evaluation report from JSON file."""
    with open(filename, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_precision_recall_at_k(report: Dict, output_file: str = "precision_recall.png"):
    """
    Plot Precision@K and Recall@K for different K values.

    Args:
        report: Evaluation report dict
        output_file: Output filename for plot
    """
    evaluation_log = report["evaluation_log"]

    # Extract metrics for each query
    k_values = [1, 3, 5, 10]
    precision_by_k = {k: [] for k in k_values}
    recall_by_k = {k: [] for k in k_values}

    for entry in evaluation_log:
        metrics = entry["metrics"]
        for k in k_values:
            if f"precision@{k}" in metrics:
                precision_by_k[k].append(metrics[f"precision@{k}"])
                recall_by_k[k].append(metrics[f"recall@{k}"])

    # Calculate means
    mean_precision = [np.mean(precision_by_k[k]) for k in k_values]
    mean_recall = [np.mean(recall_by_k[k]) for k in k_values]

    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Precision@K
    ax1.plot(k_values, mean_precision, marker='o', linewidth=2, markersize=8)
    ax1.set_xlabel('K (Number of Results)', fontsize=12)
    ax1.set_ylabel('Precision@K', fontsize=12)
    ax1.set_title('Precision@K: Quality of Top K Results', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.0)

    # Recall@K
    ax2.plot(k_values, mean_recall, marker='s', linewidth=2, markersize=8, color='green')
    ax2.set_xlabel('K (Number of Results)', fontsize=12)
    ax2.set_ylabel('Recall@K', fontsize=12)
    ax2.set_title('Recall@K: Coverage of Relevant Results', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved Precision/Recall plot to: {output_file}")
    plt.close()


def plot_latency_distribution(report: Dict, output_file: str = "latency_distribution.png"):
    """
    Plot distribution of search latencies.

    Args:
        report: Evaluation report dict
        output_file: Output filename for plot
    """
    evaluation_log = report["evaluation_log"]

    # Extract latencies
    latencies = [entry["metrics"]["search_time_ms"] for entry in evaluation_log]

    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax1.hist(latencies, bins=20, edgecolor='black', alpha=0.7)
    ax1.axvline(np.mean(latencies), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(latencies):.1f}ms')
    ax1.axvline(np.median(latencies), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(latencies):.1f}ms')
    ax1.set_xlabel('Search Latency (ms)', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Search Latency Distribution', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Box plot
    ax2.boxplot(latencies, vert=True, patch_artist=True)
    ax2.set_ylabel('Search Latency (ms)', fontsize=12)
    ax2.set_title('Latency Statistics', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')

    # Add statistics text
    stats_text = f"Min: {np.min(latencies):.1f}ms\n"
    stats_text += f"Max: {np.max(latencies):.1f}ms\n"
    stats_text += f"P95: {np.percentile(latencies, 95):.1f}ms\n"
    stats_text += f"P99: {np.percentile(latencies, 99):.1f}ms"

    ax2.text(1.15, np.median(latencies), stats_text,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=10)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved latency distribution to: {output_file}")
    plt.close()


def plot_mrr_by_query(report: Dict, output_file: str = "mrr_by_query.png"):
    """
    Plot MRR (Mean Reciprocal Rank) for each query.

    Args:
        report: Evaluation report dict
        output_file: Output filename for plot
    """
    evaluation_log = report["evaluation_log"]

    queries = [entry["query"] for entry in evaluation_log]
    mrr_scores = [entry["metrics"]["mrr"] for entry in evaluation_log]

    # Create plot
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = ['green' if score >= 0.5 else 'orange' if score >= 0.3 else 'red' for score in mrr_scores]
    bars = ax.barh(queries, mrr_scores, color=colors, edgecolor='black')

    ax.set_xlabel('MRR Score', fontsize=12)
    ax.set_ylabel('Query', fontsize=12)
    ax.set_title('Mean Reciprocal Rank by Query', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.0)
    ax.grid(True, alpha=0.3, axis='x')

    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, mrr_scores)):
        ax.text(score + 0.02, i, f'{score:.3f}', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved MRR plot to: {output_file}")
    plt.close()


def plot_metrics_summary(report: Dict, output_file: str = "metrics_summary.png"):
    """
    Create a comprehensive summary dashboard of all metrics.

    Args:
        report: Evaluation report dict
        output_file: Output filename for plot
    """
    evaluation_log = report["evaluation_log"]

    # Extract data
    queries = [entry["query"] for entry in evaluation_log]
    precision_3 = [entry["metrics"]["precision@3"] for entry in evaluation_log]
    recall_3 = [entry["metrics"]["recall@3"] for entry in evaluation_log]
    mrr = [entry["metrics"]["mrr"] for entry in evaluation_log]
    latencies = [entry["metrics"]["search_time_ms"] for entry in evaluation_log]

    # Create 2x2 subplot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Precision vs Recall (scatter)
    ax1.scatter(recall_3, precision_3, s=100, alpha=0.6, edgecolors='black')
    for i, query in enumerate(queries):
        ax1.annotate(query[:10] + '...', (recall_3[i], precision_3[i]),
                    fontsize=8, alpha=0.7)
    ax1.set_xlabel('Recall@3', fontsize=12)
    ax1.set_ylabel('Precision@3', fontsize=12)
    ax1.set_title('Precision vs Recall Trade-off', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0, 1.0)

    # 2. Performance by Query
    x = np.arange(len(queries))
    width = 0.25
    ax2.bar(x - width, precision_3, width, label='Precision@3', alpha=0.8)
    ax2.bar(x, recall_3, width, label='Recall@3', alpha=0.8)
    ax2.bar(x + width, mrr, width, label='MRR', alpha=0.8)
    ax2.set_xlabel('Query', fontsize=12)
    ax2.set_ylabel('Score', fontsize=12)
    ax2.set_title('Metrics by Query', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([q[:15] + '...' for q in queries], rotation=45, ha='right')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim(0, 1.0)

    # 3. Overall Metrics (pie chart)
    overall_scores = [
        np.mean(precision_3),
        np.mean(recall_3),
        np.mean(mrr)
    ]
    labels = [f'P@3\n{overall_scores[0]:.3f}',
              f'R@3\n{overall_scores[1]:.3f}',
              f'MRR\n{overall_scores[2]:.3f}']

    ax3.pie(overall_scores, labels=labels, autopct='%1.1f%%',
            startangle=90, colors=['#ff9999', '#66b3ff', '#99ff99'])
    ax3.set_title('Overall Average Metrics', fontsize=14, fontweight='bold')

    # 4. Latency vs Performance
    ax4.scatter(latencies, precision_3, s=100, alpha=0.6, c=mrr,
                cmap='RdYlGn', edgecolors='black')
    ax4.set_xlabel('Search Latency (ms)', fontsize=12)
    ax4.set_ylabel('Precision@3', fontsize=12)
    ax4.set_title('Latency vs Quality Trade-off', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    cbar = plt.colorbar(ax4.collections[0], ax=ax4)
    cbar.set_label('MRR Score', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved metrics summary to: {output_file}")
    plt.close()


def generate_text_report(report: Dict, output_file: str = "evaluation_report.txt"):
    """
    Generate a text-based evaluation report.

    Args:
        report: Evaluation report dict
        output_file: Output filename for text report
    """
    evaluation_log = report["evaluation_log"]

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("="*80 + "\n")
        f.write("SEARCH EVALUATION REPORT\n")
        f.write("="*80 + "\n\n")

        f.write(f"Video ID: {report['video_id']}\n")
        f.write(f"Video URL: {report['video_url']}\n")
        f.write(f"Number of Chunks: {report['num_chunks']}\n")
        f.write(f"Evaluation Date: {report['timestamp']}\n")
        f.write(f"Number of Test Queries: {len(evaluation_log)}\n\n")

        f.write("="*80 + "\n")
        f.write("OVERALL METRICS\n")
        f.write("="*80 + "\n\n")

        # Calculate overall metrics
        all_precision_3 = [e["metrics"]["precision@3"] for e in evaluation_log]
        all_recall_3 = [e["metrics"]["recall@3"] for e in evaluation_log]
        all_mrr = [e["metrics"]["mrr"] for e in evaluation_log]
        all_latency = [e["metrics"]["search_time_ms"] for e in evaluation_log]

        f.write(f"Mean Precision@3:     {np.mean(all_precision_3):.4f} ± {np.std(all_precision_3):.4f}\n")
        f.write(f"Mean Recall@3:        {np.mean(all_recall_3):.4f} ± {np.std(all_recall_3):.4f}\n")
        f.write(f"Mean MRR:             {np.mean(all_mrr):.4f} ± {np.std(all_mrr):.4f}\n")
        f.write(f"\nMean Latency:         {np.mean(all_latency):.2f}ms\n")
        f.write(f"Median Latency:       {np.median(all_latency):.2f}ms\n")
        f.write(f"P95 Latency:          {np.percentile(all_latency, 95):.2f}ms\n")
        f.write(f"P99 Latency:          {np.percentile(all_latency, 99):.2f}ms\n\n")

        f.write("="*80 + "\n")
        f.write("PER-QUERY RESULTS\n")
        f.write("="*80 + "\n\n")

        for i, entry in enumerate(evaluation_log, 1):
            query = entry["query"]
            metrics = entry["metrics"]

            f.write(f"Query {i}: {query}\n")
            f.write(f"  Precision@3: {metrics['precision@3']:.4f}\n")
            f.write(f"  Recall@3:    {metrics['recall@3']:.4f}\n")
            f.write(f"  MRR:         {metrics['mrr']:.4f}\n")
            f.write(f"  Latency:     {metrics['search_time_ms']:.2f}ms\n")
            f.write(f"  Retrieved:   {entry['retrieved_chunks'][:5]}\n")
            f.write(f"  Relevant:    {entry['relevant_chunks']}\n\n")

        f.write("="*80 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*80 + "\n")

    print(f"Saved text report to: {output_file}")


def main():
    """Generate all visualizations from evaluation report."""
    print("\nGenerating evaluation visualizations...")

    try:
        report = load_evaluation_report()

        print(f"\nLoaded report with {len(report['evaluation_log'])} queries\n")

        # Generate all plots
        plot_precision_recall_at_k(report)
        plot_latency_distribution(report)
        plot_mrr_by_query(report)
        plot_metrics_summary(report)

        # Generate text report
        generate_text_report(report)

        print("\n" + "="*80)
        print("All visualizations generated successfully!")
        print("="*80)

    except FileNotFoundError:
        print("Error: evaluation_report.json not found.")
        print("Please run evaluation.py first to generate the report.")


if __name__ == "__main__":
    main()
