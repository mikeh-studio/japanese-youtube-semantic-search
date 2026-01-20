#!/usr/bin/env python3
"""
Japanese YouTube Video Semantic Search Tool

This script downloads a Japanese YouTube video transcript, processes it with
Japanese tokenization, and enables semantic search using embeddings.
"""

import os

# Set threading environment variables BEFORE importing numpy/torch/faiss
# These libraries read these values during initialization
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import re
import sys
import numpy as np
from datetime import datetime
from dataclasses import asdict
from youtube_transcript_api import YouTubeTranscriptApi
from fugashi import Tagger
from sentence_transformers import SentenceTransformer
import faiss


class JapaneseYouTubeSearch:
    """Search engine for Japanese YouTube video transcripts."""

    def __init__(self, log_file="search_log.txt"):
        """Initialize the search engine with tokenizer and embedding model."""
        print("Initializing Japanese tokenizer...")
        self.tagger = Tagger()  # UniDic-lite for Japanese
        self._ws = re.compile(r"\s+")

        print("Loading embedding model (this may take a moment)...")
        self.embed_model = SentenceTransformer("intfloat/multilingual-e5-base")

        self.video_id = None
        self.video_url = None
        self.chunks = []
        self.index = None
        self.log_file = log_file

    def extract_video_id(self, url):
        """Extract video ID from YouTube URL."""
        # Handle various YouTube URL formats
        patterns = [
            r'(?:youtube\.com\/watch\?v=)([a-zA-Z0-9_-]+)',
            r'(?:youtu\.be\/)([a-zA-Z0-9_-]+)',
            r'(?:youtube\.com\/embed\/)([a-zA-Z0-9_-]+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)

        # If no pattern matches, assume the input is already a video ID
        if re.match(r'^[a-zA-Z0-9_-]{11}$', url):
            return url

        return None

    def clean_text(self, s: str) -> str:
        """Clean text by normalizing whitespace."""
        s = s.replace("\n", " ").replace("\r", " ")
        s = self._ws.sub(" ", s).strip()
        return s

    def tokenize_jp(self, s: str) -> str:
        """Tokenize Japanese text into space-separated morphemes."""
        return " ".join(w.surface for w in self.tagger(s))

    def make_embed_text(self, raw_text: str) -> str:
        """Create embedding text with both raw and tokenized versions."""
        raw_clean = self.clean_text(raw_text)
        if not raw_clean:
            return ""
        tok = self.tokenize_jp(raw_clean)
        return raw_clean + "\n" + tok

    def to_dict_line(self, x):
        """Convert transcript segment to dictionary."""
        if isinstance(x, dict):
            return x

        try:
            return asdict(x)
        except (TypeError, AttributeError):
            # Fall through to manual conversion for non-dataclass objects
            pass

        # Manually extract attributes with defaults
        return {
            "text": getattr(x, "text", ""),
            "start": getattr(x, "start", 0.0),
            "duration": getattr(x, "duration", 0.0),
        }

    def chunk_by_time_with_overlap(self, lines, window=45, overlap=15):
        """Chunk transcript into time windows with overlap."""
        chunks = []
        i = 0
        n = len(lines)

        if n == 0:
            return chunks

        # Validate parameters to prevent infinite loops
        if overlap >= window:
            raise ValueError(f"overlap ({overlap}) must be less than window ({window})")

        while i < n:
            start_time = lines[i]["start"]
            end_time_target = start_time + window

            raw_parts = []
            embed_parts = []
            j = i
            while j < n and lines[j]["start"] < end_time_target:
                raw_parts.append(lines[j]["raw_text"])
                embed_parts.append(lines[j]["embed_text"])
                j += 1

            # Handle edge case: if no lines were added to chunk
            if j == i:
                i += 1  # Force advance to avoid infinite loop
                continue

            last = lines[j - 1]
            end_time = last["start"] + last["duration"]

            raw_text = " ".join(raw_parts).strip()
            embed_text = "\n".join(embed_parts).strip()

            if embed_text:
                chunks.append({
                    "start": start_time,
                    "end": end_time,
                    "raw_text": raw_text,
                    "embed_text": embed_text
                })

            next_start = end_time_target - overlap
            initial_i = i

            while i < n and lines[i]["start"] < next_start:
                i += 1

            # Safety check: ensure i always advances to prevent infinite loop
            if i == initial_i:
                i += 1

        return chunks

    def yt_link(self, start_seconds):
        """Generate YouTube URL with timestamp."""
        return f"https://www.youtube.com/watch?v={self.video_id}&t={int(start_seconds)}s"

    def log_event(self, event_type, query=None):
        """Log events to file."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with open(self.log_file, "a", encoding="utf-8") as f:
            if event_type == "video_loaded":
                f.write(f"[{timestamp}] VIDEO_LOADED | URL: {self.video_url} | Video_ID: {self.video_id}\n")
            elif event_type == "search":
                f.write(f"[{timestamp}] SEARCH | URL: {self.video_url} | Query: {query}\n")

    def fetch_and_process_transcript(self, video_url):
        """Fetch transcript from YouTube and process it."""
        # Store the original URL
        self.video_url = video_url

        # Extract video ID
        self.video_id = self.extract_video_id(video_url)
        if not self.video_id:
            raise ValueError("Invalid YouTube URL or video ID")

        print(f"\nFetching transcript for video: {self.video_id}")

        # Fetch transcript
        ytt_api = YouTubeTranscriptApi()
        try:
            transcript = ytt_api.fetch(self.video_id, languages=["ja", "ja-JP"])
        except Exception as e:
            raise Exception(f"Failed to fetch transcript: {e}")

        print(f"Found {len(transcript)} transcript segments")

        # Convert to dictionaries
        transcript_v2 = [self.to_dict_line(x) for x in transcript]

        # Process lines
        print("Processing transcript...")
        lines = []
        for line in transcript_v2:
            raw_text = line.get("text", "")
            start = float(line.get("start", 0.0))
            duration = float(line.get("duration", 0.0))
            embed_text = self.make_embed_text(raw_text)

            if embed_text.strip():
                lines.append({
                    "start": start,
                    "duration": duration,
                    "raw_text": self.clean_text(raw_text),
                    "embed_text": embed_text,
                })

        print(f"Processed {len(lines)} lines")

        # Create chunks
        print("Creating time-based chunks...")
        self.chunks = self.chunk_by_time_with_overlap(lines, window=45, overlap=15)
        print(f"Created {len(self.chunks)} chunks")

        # Log video loaded event
        self.log_event("video_loaded")

        return len(self.chunks)

    def build_index(self):
        """Build FAISS search index from chunks."""
        if not self.chunks:
            raise ValueError("No chunks available. Run fetch_and_process_transcript first.")

        print("\nGenerating embeddings...")

        # Create records for embedding
        records = []
        for idx, c in enumerate(self.chunks):
            records.append({
                "id": f"{self.video_id}_{idx}",
                "text": c["embed_text"],
            })

        # E5 expects query/passages prefixes
        texts = ["passage: " + r["text"] for r in records]

        # Generate embeddings
        emb = self.embed_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )
        emb = np.asarray(emb, dtype="float32")

        print(f"Generated embeddings with shape: {emb.shape}")

        # Build FAISS index
        print("Building FAISS index...")
        faiss.omp_set_num_threads(1)

        dim = emb.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # Inner product (cosine similarity)
        self.index.add(emb)

        print(f"FAISS index created with {self.index.ntotal} vectors")

    def search(self, query, k=5):
        """Perform semantic search on the transcript."""
        if self.index is None:
            raise ValueError("Index not built. Run build_index first.")

        # Cap k to available vectors to avoid -1 indices from FAISS
        k = min(int(k), int(self.index.ntotal))
        if k <= 0:
            return []

        # Log search query
        self.log_event("search", query=query)

        # Tokenize query
        query_tok = self.tokenize_jp(self.clean_text(query))
        query_text = f"query: {query}\n{query_tok}"

        # Generate embedding
        query_emb = self.embed_model.encode([query_text], normalize_embeddings=True)
        query_emb = np.asarray(query_emb, dtype="float32")

        # Search FAISS index
        scores, indices = self.index.search(query_emb, k)

        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
                continue
            chunk = self.chunks[idx]
            results.append({
                "rank": i + 1,
                "score": float(score),
                "chunk_index": int(idx),
                "full_text": chunk["raw_text"],
                "url": self.yt_link(chunk["start"]),
                "start": chunk["start"],
                "end": chunk["end"]
            })

        return results

    def display_results(self, results):
        """Display search results in a formatted way."""
        for r in results:
            print(f"\n{'='*80}")
            print(f"Rank #{r['rank']} | Score: {r['score']:.4f}")
            print(f"Time: {r['start']:.1f}s - {r['end']:.1f}s ({(r['end']-r['start']):.1f}s duration)")
            print(f"URL: {r['url']}")
            print(f"{'-'*80}")
            print(f"{r['full_text'][:500]}{'...' if len(r['full_text']) > 500 else ''}")
            print(f"{'='*80}")


def main():
    """Main interactive loop."""
    print("="*80)
    print("Japanese YouTube Video Semantic Search Tool")
    print("="*80)

    # Initialize search engine
    try:
        engine = JapaneseYouTubeSearch()
    except Exception as e:
        print(f"Error initializing search engine: {e}")
        print("Make sure you have installed required packages:")
        print("  pip install youtube-transcript-api fugashi unidic-lite faiss-cpu sentence-transformers")
        sys.exit(1)

    # Get YouTube URL
    print("\nEnter YouTube video URL or video ID:")
    video_url = input("> ").strip()

    if not video_url:
        print("Error: No URL provided")
        sys.exit(1)

    # Fetch and process transcript
    try:
        engine.fetch_and_process_transcript(video_url)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Build search index
    try:
        engine.build_index()
    except Exception as e:
        print(f"Error building index: {e}")
        sys.exit(1)

    print("\n" + "="*80)
    print("Index built successfully! You can now search the transcript.")
    print("="*80)

    # Interactive search loop
    while True:
        print("\nEnter your search query (or 'quit' to exit):")
        query = input("> ").strip()

        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break

        if not query:
            print("Please enter a query")
            continue

        # Perform search
        try:
            print(f"\nSearching for: {query}")
            results = engine.search(query, k=3)
            engine.display_results(results)
        except Exception as e:
            print(f"Search error: {e}")


if __name__ == "__main__":
    main()
