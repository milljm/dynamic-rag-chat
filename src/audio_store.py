"""Chroma store for audio analysis: one shared per-branch collection.

Documents are chunk descriptions and overviews with metadata
``{audio_id, name, kind, t_start, t_end, duration}``. Queries filter on
``audio_id``, so a turn only ever searches the audio it references —
per-file isolation without per-file collections. Mirrors ``video_store``.
"""
from __future__ import annotations

from .rag_manager import RAG

AUDIO_COLLECTION = 'audio_chunks'


class AudioStore:
    """store/retrieve/delete/list for ``{branch}_audio_chunks``."""

    def __init__(self, rag: RAG, branch: str):
        self._rag = rag
        self.branch = branch or 'story'
        self._store = None  # lazy: Chroma client per collection

    # ------------------------------ internals ------------------------------

    @property
    def collection(self) -> str:
        """Chroma collection name, e.g. ``assistant_audio_chunks``."""
        assistant = bool(getattr(self._rag.opts, 'assistant_mode', False))
        prefix = RAG.collection_prefix(self.branch, AUDIO_COLLECTION,
                                       assistant)
        # pylint: disable=protected-access
        return RAG._normalize_collection_name(f'{prefix}{AUDIO_COLLECTION}')

    def _vector_store(self):
        """Cached langchain Chroma for the audio collection."""
        if self._store is None:
            # pylint: disable=protected-access
            self._store = self._rag._vector_store(self.collection)
        return self._store

    def _ready(self) -> bool:
        """Semantic store needs a configured embedder (like gold RAG)."""
        return self._rag.embeddings is not None

    @staticmethod
    def _meta(analysis, kind: str, start: float, end: float) -> dict:
        """Chroma-safe metadata for one stored segment."""
        return {
            'audio_id': analysis.audio_id,
            'name': analysis.name,
            'kind': kind,
            't_start': round(float(start), 3),
            't_end': round(float(end), 3),
            'duration': round(float(analysis.duration), 3),
        }

    # -------------------------------- public -------------------------------

    def store_analysis(self, analysis) -> int:
        """Persist chunk + overview segments. Returns documents written."""
        if not self._ready():
            return 0
        store = self._vector_store()
        self.delete_audio(analysis.audio_id)
        texts: list[str] = []
        metas: list[dict] = []
        ids: list[str] = []
        for seg in analysis.segments:
            if not str(seg.text or '').strip():
                continue
            texts.append(str(seg.text))
            metas.append(self._meta(analysis, seg.kind, seg.start, seg.end))
            ids.append(f"{analysis.audio_id}:{seg.kind}:{len(ids)}")
        if analysis.overview.strip():
            texts.append(analysis.overview.strip())
            metas.append(self._meta(analysis, 'overview', 0.0,
                                    analysis.duration))
            ids.append(f'{analysis.audio_id}:overview')
        if not texts:
            return 0
        store.add_texts(texts=texts, metadatas=metas, ids=ids)
        return len(texts)

    def retrieve(self, audio_id: str, query: str, k: int = 8) -> list:
        """Top-k segments for ONE file (metadata-filtered similarity)."""
        if not self._ready() or not str(query or '').strip():
            return []
        try:
            return self._vector_store().similarity_search(
                query, k=max(1, int(k)), filter={'audio_id': audio_id})
        except Exception:  # pylint: disable=broad-exception-caught
            return []

    def delete_audio(self, audio_id: str) -> int:
        """Drop every document for one file. Returns docs removed."""
        try:
            col = self._vector_store()._collection  # pylint: disable=protected-access
            found = col.get(where={'audio_id': audio_id}) or {}
            ids = found.get('ids') or []
            if ids:
                col.delete(ids=ids)
            return len(ids)
        except Exception:  # pylint: disable=broad-exception-caught
            return 0

    def list_audios(self) -> list[dict]:
        """[{audio_id, name, kind, segments, duration}] grouped per file."""
        try:
            col = self._vector_store()._collection  # pylint: disable=protected-access
            payload = col.get(include=['metadatas']) or {}
        except Exception:  # pylint: disable=broad-exception-caught
            return []
        rows: dict[str, dict] = {}
        for meta in payload.get('metadatas') or []:
            if not isinstance(meta, dict):
                continue
            aid = str(meta.get('audio_id') or '')
            if not aid:
                continue
            row = rows.setdefault(aid, {
                'audio_id': aid,
                'name': str(meta.get('name') or aid),
                'duration': meta.get('duration') or 0.0,
                'has_overview': False,
                'segments': 0,
            })
            kind = str(meta.get('kind') or '')
            if kind == 'overview':
                row['has_overview'] = True
            elif kind in ('summary', 'transcript'):
                row['segments'] += 1
        return sorted(rows.values(), key=lambda r: str(r['name']).lower())

    def has_analysis(self, audio_id: str) -> bool:
        """True when at least one document exists for this file."""
        return any(row['audio_id'] == audio_id for row in self.list_audios())
