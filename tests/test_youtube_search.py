#!/usr/bin/env python3
"""Tests for YouTube search functionality."""

import pytest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from youtube_search import JapaneseYouTubeSearch


class TestVideoIDExtraction:
    """Test video ID extraction from various URL formats."""

    @pytest.fixture
    def search_engine(self):
        """Create minimal search engine instance."""
        engine = object.__new__(JapaneseYouTubeSearch)
        return engine

    def test_standard_youtube_url(self, search_engine):
        """Test extraction from standard youtube.com URL."""
        url = "https://www.youtube.com/watch?v=3d1FRH7A8hI"
        video_id = search_engine.extract_video_id(url)
        assert video_id == "3d1FRH7A8hI"

    def test_short_youtube_url(self, search_engine):
        """Test extraction from youtu.be short URL."""
        url = "https://youtu.be/3d1FRH7A8hI"
        video_id = search_engine.extract_video_id(url)
        assert video_id == "3d1FRH7A8hI"

    def test_embed_url(self, search_engine):
        """Test extraction from embed URL."""
        url = "https://www.youtube.com/embed/3d1FRH7A8hI"
        video_id = search_engine.extract_video_id(url)
        assert video_id == "3d1FRH7A8hI"

    def test_plain_video_id(self, search_engine):
        """Test passing video ID directly."""
        video_id = "3d1FRH7A8hI"
        result = search_engine.extract_video_id(video_id)
        assert result == "3d1FRH7A8hI"

    def test_url_with_query_params(self, search_engine):
        """Test URL with additional query parameters."""
        url = "https://www.youtube.com/watch?v=3d1FRH7A8hI&t=120s&list=PLxyz"
        video_id = search_engine.extract_video_id(url)
        assert video_id == "3d1FRH7A8hI"

    def test_invalid_url(self, search_engine):
        """Test with invalid URL."""
        url = "https://example.com/video"
        video_id = search_engine.extract_video_id(url)
        assert video_id is None


class TestTextCleaning:
    """Test text cleaning functionality."""

    @pytest.fixture
    def search_engine(self):
        """Create minimal search engine instance."""
        engine = object.__new__(JapaneseYouTubeSearch)
        engine._ws = __import__('re').compile(r"\s+")
        return engine

    def test_clean_basic_text(self, search_engine):
        """Test cleaning basic text."""
        text = "Hello world"
        result = search_engine.clean_text(text)
        assert result == "Hello world"

    def test_clean_newlines(self, search_engine):
        """Test cleaning text with newlines."""
        text = "Line 1\nLine 2\rLine 3"
        result = search_engine.clean_text(text)
        assert "\n" not in result
        assert "\r" not in result
        assert result == "Line 1 Line 2 Line 3"

    def test_clean_multiple_spaces(self, search_engine):
        """Test normalizing multiple spaces."""
        text = "Too    many     spaces"
        result = search_engine.clean_text(text)
        assert result == "Too many spaces"

    def test_clean_leading_trailing_spaces(self, search_engine):
        """Test removing leading/trailing spaces."""
        text = "  trimmed  "
        result = search_engine.clean_text(text)
        assert result == "trimmed"

    def test_clean_empty_string(self, search_engine):
        """Test cleaning empty string."""
        text = ""
        result = search_engine.clean_text(text)
        assert result == ""


class TestToDictLine:
    """Test transcript segment conversion."""

    @pytest.fixture
    def search_engine(self):
        """Create minimal search engine instance."""
        engine = object.__new__(JapaneseYouTubeSearch)
        return engine

    def test_dict_passthrough(self, search_engine):
        """Test that dict input is returned as-is."""
        data = {"text": "hello", "start": 0.0, "duration": 5.0}
        result = search_engine.to_dict_line(data)
        assert result == data

    def test_object_with_attributes(self, search_engine):
        """Test converting object with attributes."""
        class MockSegment:
            def __init__(self):
                self.text = "test"
                self.start = 10.0
                self.duration = 5.0

        segment = MockSegment()
        result = search_engine.to_dict_line(segment)

        assert result["text"] == "test"
        assert result["start"] == 10.0
        assert result["duration"] == 5.0

    def test_missing_attributes_use_defaults(self, search_engine):
        """Test that missing attributes get default values."""
        class IncompleteSegment:
            pass

        segment = IncompleteSegment()
        result = search_engine.to_dict_line(segment)

        assert result["text"] == ""
        assert result["start"] == 0.0
        assert result["duration"] == 0.0


class TestYouTubeLink:
    """Test YouTube URL generation."""

    @pytest.fixture
    def search_engine(self):
        """Create search engine instance with video ID."""
        engine = object.__new__(JapaneseYouTubeSearch)
        engine.video_id = "testVideoID"
        return engine

    def test_link_at_start(self, search_engine):
        """Test link generation at video start."""
        url = search_engine.yt_link(0)
        assert url == "https://www.youtube.com/watch?v=testVideoID&t=0s"

    def test_link_at_integer_seconds(self, search_engine):
        """Test link generation at integer seconds."""
        url = search_engine.yt_link(120)
        assert url == "https://www.youtube.com/watch?v=testVideoID&t=120s"

    def test_link_with_float_seconds(self, search_engine):
        """Test link generation rounds float to int."""
        url = search_engine.yt_link(45.7)
        assert url == "https://www.youtube.com/watch?v=testVideoID&t=45s"


class TestSearchValidation:
    """Test search input validation."""

    @pytest.fixture
    def mock_engine(self):
        """Create a mock engine with minimal setup."""
        engine = object.__new__(JapaneseYouTubeSearch)
        # Mock the index
        class MockIndex:
            ntotal = 5
        engine.index = MockIndex()
        engine.chunks = [
            {"start": i*10, "end": (i+1)*10, "raw_text": f"chunk{i}", "embed_text": f"chunk{i}"}
            for i in range(5)
        ]
        engine.video_id = "test"

        # Mock methods needed for search
        def mock_clean(text):
            return text
        def mock_tokenize(text):
            return text
        def mock_log(event_type, query=None):
            pass
        def mock_yt_link(start):
            return f"https://youtube.com/watch?v=test&t={int(start)}s"

        engine.clean_text = mock_clean
        engine.tokenize_jp = mock_tokenize
        engine.log_event = mock_log
        engine.yt_link = mock_yt_link

        # Mock embed_model
        class MockEmbedModel:
            def encode(self, texts, normalize_embeddings=False):
                import numpy as np
                return np.array([[0.1] * 768 for _ in texts], dtype='float32')

        engine.embed_model = MockEmbedModel()

        # Mock FAISS index search
        def mock_search(query_emb, k):
            import numpy as np
            scores = np.array([[1.0 - i*0.1 for i in range(k)]], dtype='float32')
            indices = np.array([[i for i in range(k)]], dtype='int64')
            return scores, indices

        engine.index.search = mock_search

        return engine

    def test_search_no_index_raises_error(self):
        """Test search without index raises error."""
        engine = object.__new__(JapaneseYouTubeSearch)
        engine.index = None

        with pytest.raises(ValueError, match="Index not built"):
            engine.search("test query")

    def test_search_caps_k_to_available(self, mock_engine):
        """Test that k is capped to available vectors."""
        # Request more results than available
        results = mock_engine.search("test", k=100)

        # Should return at most 5 results (ntotal=5)
        assert len(results) <= 5

    def test_search_with_k_zero(self, mock_engine):
        """Test search with k=0 returns empty."""
        results = mock_engine.search("test", k=0)
        assert results == []

    def test_search_with_negative_k(self, mock_engine):
        """Test search with negative k returns empty."""
        results = mock_engine.search("test", k=-5)
        assert results == []

    def test_search_result_structure(self, mock_engine):
        """Test that search results have correct structure."""
        results = mock_engine.search("test query", k=3)

        assert len(results) > 0

        for result in results:
            assert "rank" in result
            assert "score" in result
            assert "chunk_index" in result
            assert "full_text" in result
            assert "url" in result
            assert "start" in result
            assert "end" in result

            # Check types
            assert isinstance(result["rank"], int)
            assert isinstance(result["score"], float)
            assert isinstance(result["chunk_index"], int)
            assert isinstance(result["url"], str)

    def test_search_filters_negative_indices(self, mock_engine):
        """Test that negative FAISS indices are filtered out."""
        # Mock FAISS to return some -1 indices (not found)
        def mock_search_with_negatives(query_emb, k):
            import numpy as np
            scores = np.array([[1.0, 0.9, 0.8, 0.7]], dtype='float32')
            indices = np.array([[0, -1, 2, -1]], dtype='int64')  # Some -1s
            return scores, indices

        mock_engine.index.search = mock_search_with_negatives

        results = mock_engine.search("test", k=4)

        # Should only return results with valid indices (0 and 2)
        assert len(results) == 2
        assert all(r["chunk_index"] >= 0 for r in results)
