"""Tests for the video analysis Chroma store (offline, fake embedder)."""
from __future__ import annotations

import hashlib
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.chat_utils import ChatOptions
    from src.rag_manager import RAG
    from src.video_pipeline import Segment, VideoAnalysis
    from src.video_store import VideoStore
except ImportError:  # direct run
    from chat_utils import ChatOptions  # type: ignore
    from rag_manager import RAG  # type: ignore
    from video_pipeline import Segment, VideoAnalysis  # type: ignore
    from video_store import VideoStore  # type: ignore


class _FakeEmbedder:
    """Deterministic bag-of-hash embeddings; no network, no downloads."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in str(text).lower().split():
            digest = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[digest % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _analysis(video_id: str = 'vid00001') -> VideoAnalysis:
    return VideoAnalysis(
        video_id=video_id, name='demo.mp4', size=100, duration=10.0,
        fps=10.0, width=320, height=240, codec='h264', config='cfg',
        overview='A red cube rotates on a table.',
        segments=[
            Segment(start=0.0, end=5.0, text='A red cube rotates on a table.',
                    kind='summary', frame_files=['frame_00001.jpg']),
            Segment(start=5.0, end=10.0, text='The cube turns blue and bounces.',
                    kind='summary', frame_files=['frame_00002.jpg']),
            Segment(start=1.0, end=2.0, text='hello world', kind='transcript'),
        ],
    )


class VideoStoreTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rag = RAG(None, None,
                       ChatOptions(vector_dir=self.tmp.name,
                                   assistant_mode=True))
        self.store = VideoStore(self.rag, 'assistant')

    def test_collection_name_follows_branch_convention(self):
        self.assertEqual(self.store.collection, 'assistant_video_frames')
        story = VideoStore(self.rag, 'story')
        self.assertEqual(story.collection, 'story_video_frames')

    def test_store_without_embeddings_is_noop(self):
        self.assertEqual(self.store.store_analysis(_analysis()), 0)
        self.assertEqual(self.store.retrieve('vid00001', 'red cube'), [])
        self.assertEqual(self.store.list_videos(), [])

    def test_roundtrip_store_retrieve_delete(self):
        self.rag.embeddings = _FakeEmbedder()
        analysis = _analysis()
        written = self.store.store_analysis(analysis)
        self.assertEqual(written, 4)  # 3 segments + overview
        rows = self.store.list_videos()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['video_id'], 'vid00001')
        self.assertEqual(rows[0]['name'], 'demo.mp4')
        self.assertEqual(rows[0]['segments'], 3)
        self.assertTrue(rows[0]['has_overview'])
        self.assertTrue(self.store.has_analysis('vid00001'))
        # Similarity lands on the matching segment.
        hits = self.store.retrieve('vid00001', 'blue cube bounces', k=2)
        self.assertTrue(hits)
        self.assertIn('blue', hits[0].page_content)
        # Other video ids see nothing.
        self.assertEqual(self.store.retrieve('other', 'blue cube bounces'), [])
        # Re-store replaces (no duplicates).
        self.store.store_analysis(analysis)
        self.assertEqual(len(self.store.list_videos()), 1)
        again = self.store.list_videos()[0]
        self.assertEqual(again['segments'], 3)
        # Delete clears the video only.
        self.assertGreater(self.store.delete_video('vid00001'), 0)
        self.assertEqual(self.store.list_videos(), [])
        self.assertFalse(self.store.has_analysis('vid00001'))

    def test_empty_segments_store_nothing(self):
        self.rag.embeddings = _FakeEmbedder()
        bare = SimpleNamespace(
            video_id='empty01', name='x.mp4', duration=0.0, segments=[],
            overview='   ',
        )
        self.assertEqual(self.store.store_analysis(bare), 0)
        self.assertEqual(self.store.list_videos(), [])


if __name__ == '__main__':
    unittest.main()
