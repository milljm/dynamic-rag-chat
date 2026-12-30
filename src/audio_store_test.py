"""Tests for the audio analysis Chroma store (offline, fake embedder)."""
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
    from src.audio_store import AudioStore
except ImportError:  # direct run
    from chat_utils import ChatOptions  # type: ignore
    from rag_manager import RAG  # type: ignore
    from audio_store import AudioStore  # type: ignore


class _FakeEmbedder:
    """Deterministic bag-of-hash embeddings; no network, no downloads."""

    def __init__(self, dim: int = 64):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        """Deterministic unit vector from token hashes."""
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


def _analysis(audio_id: str = 'aud00001') -> SimpleNamespace:
    """One analyzed audio file with two chunk summaries + overview."""
    return SimpleNamespace(
        audio_id=audio_id, name='demo.mp3', duration=10.0,
        overview='An upbeat synth track.',
        segments=[
            SimpleNamespace(start=0.0, end=5.0, kind='summary',
                            text='An upbeat synth track.'),
            SimpleNamespace(start=5.0, end=10.0, kind='summary',
                            text='The chorus drops with heavy bass.'),
        ],
    )


class AudioStoreTest(unittest.TestCase):
    """store/retrieve/delete/list against the fake embedder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rag = RAG(None, None,
                       ChatOptions(vector_dir=self.tmp.name,
                                   assistant_mode=True))
        self.store = AudioStore(self.rag, 'assistant')

    def test_collection_name_follows_branch_convention(self):
        self.assertEqual(self.store.collection, 'assistant_audio_chunks')
        story = AudioStore(self.rag, 'story')
        self.assertEqual(story.collection, 'story_audio_chunks')

    def test_store_without_embeddings_is_noop(self):
        self.assertEqual(self.store.store_analysis(_analysis()), 0)
        self.assertEqual(self.store.retrieve('aud00001', 'synth'), [])
        self.assertEqual(self.store.list_audios(), [])

    def test_roundtrip_store_retrieve_delete(self):
        self.rag.embeddings = _FakeEmbedder()
        analysis = _analysis()
        written = self.store.store_analysis(analysis)
        self.assertEqual(written, 3)  # 2 segments + overview
        rows = self.store.list_audios()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['audio_id'], 'aud00001')
        self.assertEqual(rows[0]['name'], 'demo.mp3')
        self.assertEqual(rows[0]['segments'], 2)
        self.assertTrue(rows[0]['has_overview'])
        self.assertTrue(self.store.has_analysis('aud00001'))
        # Similarity lands on the matching segment.
        hits = self.store.retrieve('aud00001', 'heavy bass chorus', k=2)
        self.assertTrue(hits)
        self.assertIn('bass', hits[0].page_content)
        # Other audio ids see nothing.
        self.assertEqual(self.store.retrieve('other', 'heavy bass chorus'), [])
        # Re-store replaces (no duplicates).
        self.store.store_analysis(analysis)
        self.assertEqual(len(self.store.list_audios()), 1)
        again = self.store.list_audios()[0]
        self.assertEqual(again['segments'], 2)
        # Delete clears the file only.
        self.assertGreater(self.store.delete_audio('aud00001'), 0)
        self.assertEqual(self.store.list_audios(), [])
        self.assertFalse(self.store.has_analysis('aud00001'))

    def test_empty_segments_store_nothing(self):
        self.rag.embeddings = _FakeEmbedder()
        bare = SimpleNamespace(
            audio_id='empty001', name='x.mp3', duration=0.0, segments=[],
            overview='   ',
        )
        self.assertEqual(self.store.store_analysis(bare), 0)
        self.assertEqual(self.store.list_audios(), [])


if __name__ == '__main__':
    unittest.main()
