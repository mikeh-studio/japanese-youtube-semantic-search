# Evaluation Framework Guide

This guide explains how to use the evaluation framework to measure and improve search quality.

## Overview

The evaluation framework provides:

1. **Relevance Metrics** - Precision, Recall, MRR, NDCG
2. **Performance Benchmarking** - Latency statistics
3. **Visualizations** - Charts and graphs
4. **Automated Reports** - JSON and text outputs

## Quick Start

### 1. Run Evaluation

```bash
python evaluation.py
```

This will:
- Load the default test video
- Run evaluation on sample test queries
- Generate `evaluation_report.json`
- Print metrics to console

### 2. Generate Visualizations

```bash
python visualize_metrics.py
```

This creates:
- `precision_recall.png` - Precision@K and Recall@K curves
- `latency_distribution.png` - Search speed statistics
- `mrr_by_query.png` - Ranking quality per query
- `metrics_summary.png` - Comprehensive dashboard
- `evaluation_report.txt` - Detailed text report

## Metrics Explained

### Precision@K
**What it measures**: Of the top K results returned, what fraction are relevant?

**Formula**: `(# relevant in top K) / K`

**Example**: If you search and get 3 results, and 2 are relevant:
- Precision@3 = 2/3 = 0.67

**Good score**: > 0.7
**When to optimize**: When users complain about irrelevant results in top positions

### Recall@K
**What it measures**: Of all relevant items, what fraction did we retrieve in top K?

**Formula**: `(# relevant in top K) / (total # relevant)`

**Example**: If there are 5 relevant chunks total, and top 3 results contain 2 of them:
- Recall@3 = 2/5 = 0.40

**Good score**: > 0.6
**When to optimize**: When users say they can't find what they're looking for

### Mean Reciprocal Rank (MRR)
**What it measures**: Where does the first relevant result appear?

**Formula**: `1 / (rank of first relevant result)`

**Example**:
- First relevant result at position 1: MRR = 1.0
- First relevant result at position 2: MRR = 0.5
- First relevant result at position 5: MRR = 0.2

**Good score**: > 0.8
**When to optimize**: When the best result isn't at the top

### NDCG@K (Normalized Discounted Cumulative Gain)
**What it measures**: How good is the ranking, considering graded relevance?

**Use case**: When some results are "very relevant" and others are "somewhat relevant"

**Good score**: > 0.7
**When to optimize**: When you have fine-grained relevance labels

### Search Latency
**What it measures**: How fast is search?

**Metrics tracked**:
- Mean latency (average)
- Median latency (typical experience)
- P95 latency (95% of queries are faster than this)
- P99 latency (worst case for most users)

**Good scores**:
- Mean: < 100ms (excellent), < 500ms (acceptable)
- P95: < 200ms (excellent), < 1000ms (acceptable)

## Creating Test Sets

### Option 1: Manual Labeling (Most Accurate)

```python
test_set = [
    {
        "query": "愛羅大丈夫",
        "relevant_chunks": [30, 31, 32],  # Manually verified
        "description": "Scenes where Aira's safety is discussed"
    },
    # Add more...
]
```

**Steps:**
1. Watch the video
2. For each test query, note which time ranges (chunks) are relevant
3. Map time ranges to chunk indices

### Option 2: User Behavior Data (Production)

If you have a live system:

```python
# Clicks indicate relevance
clicked_chunks = analyze_click_logs(query)

# Dwell time > 10s indicates relevance
relevant_chunks = get_chunks_with_high_dwell_time(query)
```

### Option 3: Crowdsourcing (Scale)

Use platforms like Amazon Mechanical Turk:
1. Show workers a query
2. Show them search results
3. Ask them to mark relevant/not relevant
4. Aggregate labels from multiple workers

## Running Custom Evaluations

### Evaluate Your Own Test Set

```python
from evaluation import SearchEvaluator, JapaneseYouTubeSearch

# Initialize
engine = JapaneseYouTubeSearch()
engine.fetch_and_process_transcript("YOUR_VIDEO_URL")
engine.build_index()

evaluator = SearchEvaluator(engine)

# Your test queries
my_test_set = [
    {"query": "your query", "relevant_chunks": [1, 2, 3]},
    # ... more queries
]

# Run evaluation
results = evaluator.evaluate_test_set(my_test_set)
print(results)
```

### Benchmark Performance Only

```python
# Test search speed with 100 random queries
stats = evaluator.benchmark_performance(num_queries=100)
```

## Interpreting Results

### Scenario 1: High Precision, Low Recall
**Symptoms**: P@3 = 0.9, R@3 = 0.3
**Meaning**: Results are relevant but incomplete
**Fix**: Return more results, improve retrieval coverage

### Scenario 2: Low Precision, High Recall
**Symptoms**: P@3 = 0.4, R@3 = 0.8
**Meaning**: Finding relevant stuff, but lots of noise
**Fix**: Improve ranking model, use re-ranking

### Scenario 3: Low MRR
**Symptoms**: P@3 = 0.7, MRR = 0.3
**Meaning**: Relevant results are buried
**Fix**: Improve ranking, consider user preferences

### Scenario 4: High Latency
**Symptoms**: P95 > 1000ms
**Meaning**: Search is too slow
**Fix**:
- Use smaller embedding model
- Implement caching
- Use approximate nearest neighbors (FAISS-IVF)
- Deploy to faster hardware

## Best Practices

### 1. Test Set Size
- **Minimum**: 20-30 queries
- **Good**: 100+ queries
- **Production**: 500-1000+ queries

### 2. Query Diversity
Include queries that are:
- Short vs long
- Common vs rare
- Broad vs specific
- Positive vs negative sentiment

### 3. Regular Evaluation
- Run evaluation before every model change
- Track metrics over time
- Set up automated regression tests

### 4. Balancing Metrics
Don't optimize for one metric alone:
- **Precision vs Recall**: Trade-off between quality and coverage
- **Quality vs Latency**: Trade-off between accuracy and speed
- **Complexity vs Interpretability**: Trade-off between fancy models and understanding

## Troubleshooting

### "All metrics are zero"
**Cause**: Ground truth labels don't match retrieved chunks
**Fix**:
1. Print retrieved chunk indices
2. Verify your ground truth labels are correct
3. Check if chunks are being indexed properly

### "Latency is very high"
**Causes**:
- Large embedding model
- CPU encoding (not GPU)
- Inefficient FAISS index

**Fixes**:
- Use smaller model (e5-small vs e5-base)
- Use GPU if available
- Use FAISS IVF index for large datasets

### "Results don't match manual testing"
**Cause**: Test set might not represent real usage
**Fix**: Collect real user queries and feedback

## Next Steps

### Improve Your Evaluation

1. **Expand test set** to 100+ queries
2. **Add graded relevance** (not just binary)
3. **Include negative examples** (queries with no relevant results)
4. **Track metrics over time** (regression testing)

### Improve Your Search

Based on evaluation results:
1. **Low precision**: Better ranking model, query expansion
2. **Low recall**: Larger K, query relaxation
3. **High latency**: Model optimization, caching
4. **Poor MRR**: Re-ranking with cross-encoder

## Example: Full Evaluation Workflow

```python
# 1. Create comprehensive test set
test_set = create_my_test_set()  # 50+ queries

# 2. Run evaluation
evaluator = SearchEvaluator(engine)
results = evaluator.evaluate_test_set(test_set)

# 3. Check if quality is acceptable
if results["mean_precision@3"] < 0.7:
    print("WARNING: Low precision!")

if results["mean_mrr"] < 0.5:
    print("WARNING: Poor ranking!")

# 4. Benchmark performance
perf = evaluator.benchmark_performance(100)

if perf["p95_latency_ms"] > 500:
    print("WARNING: High latency!")

# 5. Generate visualizations
import visualize_metrics
visualize_metrics.main()

# 6. Save everything
evaluator.save_evaluation_report()
```

## Resources

- [Information Retrieval Metrics](https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval))
- [NDCG Explained](https://en.wikipedia.org/wiki/Discounted_cumulative_gain)
- [A/B Testing Best Practices](https://www.exp-platform.com/Documents/2014%20experimentersRulesOfThumb.pdf)

## Questions?

Common questions:

**Q: How many test queries do I need?**
A: Start with 20-30, aim for 100+ for production

**Q: How do I choose ground truth?**
A: Manual labeling for quality, user behavior for scale

**Q: What's a good Precision@3?**
A: > 0.7 is good, > 0.8 is excellent

**Q: Should I optimize for precision or recall?**
A: Depends on use case - both matter, but precision usually matters more for top results

**Q: How often should I run evaluation?**
A: Before every model change, and weekly for production systems
