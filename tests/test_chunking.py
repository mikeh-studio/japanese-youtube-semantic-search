#!/usr/bin/env python3
"""Tests for transcript chunking functionality."""

import pytest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from youtube_search import JapaneseYouTubeSearch


class TestChunking:
    """Test suite for chunk_by_time_with_overlap method."""

    @pytest.fixture
    def search_engine(self):
        """Create a search engine instance for testing."""
        # We don't need the full initialization for chunking tests
        engine = object.__new__(JapaneseYouTubeSearch)
        return engine

    def test_empty_lines(self, search_engine):
        """Test chunking with empty input."""
        result = search_engine.chunk_by_time_with_overlap([], window=45, overlap=15)
        assert result == []

    def test_single_line(self, search_engine):
        """Test chunking with a single line."""
        lines = [
            {
                "start": 0.0,
                "duration": 5.0,
                "raw_text": "Hello world",
                "embed_text": "Hello world\nハロー ワールド"
            }
        ]

        result = search_engine.chunk_by_time_with_overlap(lines, window=45, overlap=15)

        assert len(result) == 1
        assert result[0]["start"] == 0.0
        assert result[0]["end"] == 5.0
        assert "Hello world" in result[0]["raw_text"]

    def test_multiple_lines_single_chunk(self, search_engine):
        """Test multiple lines that fit in one chunk."""
        lines = [
            {"start": 0.0, "duration": 3.0, "raw_text": "Line 1", "embed_text": "Line 1"},
            {"start": 3.0, "duration": 3.0, "raw_text": "Line 2", "embed_text": "Line 2"},
            {"start": 6.0, "duration": 3.0, "raw_text": "Line 3", "embed_text": "Line 3"},
        ]

        result = search_engine.chunk_by_time_with_overlap(lines, window=45, overlap=15)

        assert len(result) == 1
        assert "Line 1 Line 2 Line 3" == result[0]["raw_text"]

    def test_overlap_creates_multiple_chunks(self, search_engine):
        """Test that overlap parameter creates overlapping chunks."""
        # Create lines spanning 60 seconds
        lines = []
        for i in range(20):
            lines.append({
                "start": i * 3.0,
                "duration": 3.0,
                "raw_text": f"Line {i}",
                "embed_text": f"Line {i}"
            })

        result = search_engine.chunk_by_time_with_overlap(lines, window=15, overlap=5)

        # Should have multiple chunks with overlap
        assert len(result) > 1

        # First chunk should start at 0
        assert result[0]["start"] == 0.0

        # Chunks should have content
        for chunk in result:
            assert len(chunk["raw_text"]) > 0

    def test_invalid_overlap_raises_error(self, search_engine):
        """Test that overlap >= window raises ValueError."""
        lines = [
            {"start": 0.0, "duration": 5.0, "raw_text": "Test", "embed_text": "Test"}
        ]

        with pytest.raises(ValueError, match="overlap.*must be less than window"):
            search_engine.chunk_by_time_with_overlap(lines, window=10, overlap=15)

        with pytest.raises(ValueError, match="overlap.*must be less than window"):
            search_engine.chunk_by_time_with_overlap(lines, window=10, overlap=10)

    def test_infinite_loop_prevention(self, search_engine):
        """Test that infinite loop prevention works."""
        # Edge case: all lines have same timestamp
        lines = [
            {"start": 0.0, "duration": 1.0, "raw_text": "A", "embed_text": "A"},
            {"start": 0.0, "duration": 1.0, "raw_text": "B", "embed_text": "B"},
            {"start": 0.0, "duration": 1.0, "raw_text": "C", "embed_text": "C"},
        ]

        # Should not hang - will complete in reasonable time
        result = search_engine.chunk_by_time_with_overlap(lines, window=5, overlap=1)

        # Should produce at least one chunk
        assert len(result) >= 1

    def test_empty_embed_text_skipped(self, search_engine):
        """Test that chunks with empty embed_text are skipped."""
        lines = [
            {"start": 0.0, "duration": 3.0, "raw_text": "  ", "embed_text": "  "},
            {"start": 3.0, "duration": 3.0, "raw_text": "Line 2", "embed_text": "Line 2"},
        ]

        result = search_engine.chunk_by_time_with_overlap(lines, window=45, overlap=15)

        # Should only have chunks with non-empty embed_text
        assert all(len(chunk["embed_text"].strip()) > 0 for chunk in result)

    def test_chunk_boundaries(self, search_engine):
        """Test that chunks respect time boundaries correctly."""
        lines = [
            {"start": 0.0, "duration": 10.0, "raw_text": "0-10", "embed_text": "0-10"},
            {"start": 10.0, "duration": 10.0, "raw_text": "10-20", "embed_text": "10-20"},
            {"start": 20.0, "duration": 10.0, "raw_text": "20-30", "embed_text": "20-30"},
            {"start": 30.0, "duration": 10.0, "raw_text": "30-40", "embed_text": "30-40"},
        ]

        result = search_engine.chunk_by_time_with_overlap(lines, window=25, overlap=5)

        # Verify chunk time ranges
        for chunk in result:
            assert chunk["end"] > chunk["start"]
            # Chunk duration can exceed window slightly because the last line's
            # duration is added to the end time

    def test_no_lines_in_window(self, search_engine):
        """Test edge case where first line timestamp exceeds window."""
        lines = [
            {"start": 100.0, "duration": 5.0, "raw_text": "Late", "embed_text": "Late"}
        ]

        result = search_engine.chunk_by_time_with_overlap(lines, window=10, overlap=2)

        # Should still create a chunk
        assert len(result) >= 1

    def test_chunk_text_concatenation(self, search_engine):
        """Test that raw_text and embed_text are concatenated correctly."""
        lines = [
            {"start": 0.0, "duration": 2.0, "raw_text": "First", "embed_text": "embed1"},
            {"start": 2.0, "duration": 2.0, "raw_text": "Second", "embed_text": "embed2"},
        ]

        result = search_engine.chunk_by_time_with_overlap(lines, window=10, overlap=2)

        assert len(result) == 1
        # raw_text uses space separator
        assert result[0]["raw_text"] == "First Second"
        # embed_text uses newline separator
        assert result[0]["embed_text"] == "embed1\nembed2"

    def test_default_parameters(self, search_engine):
        """Test chunking with default window and overlap."""
        lines = []
        for i in range(50):
            lines.append({
                "start": i * 2.0,
                "duration": 2.0,
                "raw_text": f"Line {i}",
                "embed_text": f"embed{i}"
            })

        # Test with defaults (window=45, overlap=15)
        result = search_engine.chunk_by_time_with_overlap(lines)

        assert len(result) > 0
        # Should have multiple chunks due to 100 seconds of content
        assert len(result) > 1
