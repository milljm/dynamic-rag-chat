"""Chroma store for video analysis: one shared per-branch collection.

Documents are segment summaries and transcript lines with metadata
``{video_id, name, kind, t_start, t_end, frames}``. Queries filter on
``video_id``, so a turn only ever searches the videos it references —
per-video isolation without per-video collections.
"""
from __future__ import annotations

from .rag_manager import RAG

VIDEO_COLLECTION = 'video_frames'


class VideoStore:
    """store/retrieve/delete/list for ``{branch}_video_frames``."""

    def __init__(self, rag: RAG, branch: str):
        self._rag = rag
        self.branch = branch or 'story'
        self._store = None  # lazy: Chroma client per collection

    # ------------------------------ internals ------------------------------

    @property
    def collection(self) -> str:
        """Chroma collection name, e.g. ``assistant_video_frames``."""
        assistant = bool(getattr(self._rag.opts, 'assistant_mode', False))
        prefix = RAG.collection_prefix(self.branch, VIDEO_COLLECTION,
                                       assistant)
        # pylint: disable=protected-access
        return RAG._normalize_collection_name(f'{prefix}{VIDEO_COLLECTION}')

    def _vector_store(self):
        """Cached langchain Chroma for the video collection."""
        if self._store is None:
            # pylint: disable=protected-access
            self._store = self._rag._vector_store(self.collection)
        return self._store

    def _ready(self) -> bool:
        """Semantic store needs a configured embedder (like gold RAG)."""
        return self._rag.embeddings is not None

    @staticmethod
    def _meta(analysis, kind: str, start: float, end: float,
              frames: str = '') -> dict:
        """Chroma-safe metadata for one stored segment."""
        return {
            'video_id': analysis.video_id,
            'name': analysis.name,
            'kind': kind,
            't_start': round(float(start), 3),
            't_end': round(float(end), 3),
            'duration': round(float(analysis.duration), 3),
            'frames': frames,
        }

    # -------------------------------- public -------------------------------

    def store_analysis(self, analysis) -> int:
        """Persist summary + transcript segments. Returns documents written."""
        if not self._ready():
            return 0
        store = self._vector_store()
        self.delete_video(analysis.video_id)
        texts: list[str] = []
        metas: list[dict] = []
        ids: list[str] = []
        for seg in analysis.segments:
            if not str(seg.text or '').strip():
                continue
            texts.append(str(seg.text))
            metas.append(self._meta(
                analysis, seg.kind, seg.start, seg.end,
                frames=','.join(seg.frame_files or []),
            ))
            ids.append(f"{analysis.video_id}:{seg.kind}:{len(ids)}")
        if analysis.overview.strip():
            texts.append(analysis.overview.strip())
            metas.append(self._meta(analysis, 'overview', 0.0,
                                    analysis.duration))
            ids.append(f'{analysis.video_id}:overview')
        if not texts:
            return 0
        store.add_texts(texts=texts, metadatas=metas, ids=ids)
        return len(texts)

    def retrieve(self, video_id: str, query: str, k: int = 8) -> list:
        """Top-k segments for ONE video (metadata-filtered similarity)."""
        if not self._ready() or not str(query or '').strip():
            return []
        try:
            return self._vector_store().similarity_search(
                query, k=max(1, int(k)), filter={'video_id': video_id})
        except Exception:  # pylint: disable=broad-exception-caught
            return []

    def delete_video(self, video_id: str) -> int:
        """Drop every document for one video. Returns docs removed."""
        try:
            col = self._vector_store()._collection  # pylint: disable=protected-access
            found = col.get(where={'video_id': video_id}) or {}
            ids = found.get('ids') or []
            if ids:
                col.delete(ids=ids)
            return len(ids)
        except Exception:  # pylint: disable=broad-exception-caught
            return 0

    def list_videos(self) -> list[dict]:
        """[{video_id, name, kind, segments, duration}] grouped per video."""
        try:
            col = self._vector_store()._collection  # pylint: disable=protected-access
            payload = col.get(include=['metadatas']) or {}
        except Exception:  # pylint: disable=broad-exception-caught
            return []
        rows: dict[str, dict] = {}
        for meta in payload.get('metadatas') or []:
            if not isinstance(meta, dict):
                continue
            vid = str(meta.get('video_id') or '')
            if not vid:
                continue
            row = rows.setdefault(vid, {
                'video_id': vid,
                'name': str(meta.get('name') or vid),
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

    def has_analysis(self, video_id: str) -> bool:
        """True when at least one document exists for this video."""
        return any(row['video_id'] == video_id for row in self.list_videos())
