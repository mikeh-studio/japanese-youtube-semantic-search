# Japanese YouTube Video Semantic Search Tool

A Python tool that enables semantic search on Japanese YouTube video transcripts using AI embeddings.

## Features

- 🎥 Fetches Japanese transcripts from YouTube videos
- 🇯🇵 Japanese text tokenization using Fugashi/UniDic
- 🔍 Semantic search (meaning-based, not just keyword matching)
- ⚡ Fast similarity search using FAISS
- 🎯 Returns timestamped results with YouTube links
- 📝 Automatic logging of searches with timestamps
- 📊 **Comprehensive evaluation framework** with precision, recall, MRR metrics
- 📈 **Performance benchmarking** capabilities
- 🎨 **Automated visualizations** of search quality metrics

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the script:
```bash
python youtube_search.py
```

Or make it executable:
```bash
chmod +x youtube_search.py
./youtube_search.py
```

## Usage

### Interactive Mode

Run the script and follow the prompts:

```bash
python youtube_search.py
```

1. **Enter YouTube URL**: Paste the full YouTube URL or just the video ID
   - Example: `https://www.youtube.com/watch?v=3d1FRH7A8hI`
   - Or: `3d1FRH7A8hI`

2. **Wait for processing**: The script will:
   - Download the Japanese transcript
   - Tokenize the text
   - Generate embeddings
   - Build the search index

3. **Enter search queries**: Type your search query in Japanese
   - Example: `祖母会い`
   - Example: `前回のゲスト`
   - Example: `3期について`

4. **View results**: Get top 3 results with:
   - Similarity score (higher = better match)
   - Timestamp range
   - YouTube URL with timestamp
   - Full text excerpt

5. **Continue searching**: Enter more queries or type `quit` to exit

## Logging

All searches are automatically logged to `search_log.txt` in the same directory as the script. The log includes:

- **Timestamp**: When the event occurred
- **Video URL**: The YouTube video being searched
- **Video ID**: The extracted video identifier
- **Search Query**: The Japanese text query used

This is useful for:
- Tracking search history
- Analyzing search patterns
- Debugging issues
- Keeping records of research queries

## Evaluation & Metrics

This project includes a professional evaluation framework for measuring search quality:

### Quick Start

Run the full evaluation pipeline:
```bash
./run_full_evaluation.sh
```

Or run components separately:
```bash
# Run evaluation
python evaluation.py

# Generate visualizations
python visualize_metrics.py
```

### Metrics Provided

- **Precision@K**: What fraction of top K results are relevant?
- **Recall@K**: What fraction of relevant items were found in top K?
- **MRR (Mean Reciprocal Rank)**: Where does the first relevant result appear?
- **NDCG**: Quality of ranking with graded relevance
- **Latency**: Search speed (mean, median, P95, P99)

### Visualizations Generated

- Precision/Recall curves
- Latency distributions
- MRR by query
- Comprehensive metrics dashboard

See [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md) for detailed documentation.

## Technical Details

- **Chunk Size**: 45-second windows with 15-second overlap
- **Embedding Model**: intfloat/multilingual-e5-base (768 dimensions)
- **Search Algorithm**: FAISS Inner Product (cosine similarity)
- **Results**: Top 3 by default (customizable in code)
- **Log File**: search_log.txt (created automatically)

## Requirements

- Python 3.7+
- Internet connection (for downloading transcripts and models)
- ~2GB disk space (for embedding model on first run)

## Troubleshooting

**"No transcript found"**
- Video may not have Japanese captions
- Check video ID is correct

**"Model download slow"**
- First run downloads the embedding model (~500MB)
- Subsequent runs use cached model

**Low similarity scores (<0.7)**
- Query might not match video content
- Try different phrasing or keywords
