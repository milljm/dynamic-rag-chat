"""Tests for the audio attachment pipeline (ffmpeg-gated where needed)."""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.audio_pipeline import (
        CHUNK_MAX_SECONDS, CHUNK_MIN_SECONDS, DEFAULT_CHUNK_SECONDS,
        AudioAnalysis, AudioConfig, Segment, _chunk_part, _fmt_ts, _spread,
        analyze_audio, analysis_dir, audio_path, build_audio_timeline,
        extract_mono_wav, load_analysis, probe_audio, save_analysis,
        split_chunks, summarize_chunks,
    )
except ImportError:  # direct run
    from audio_pipeline import (  # type: ignore
        CHUNK_MAX_SECONDS, CHUNK_MIN_SECONDS, DEFAULT_CHUNK_SECONDS,
        AudioAnalysis, AudioConfig, Segment, _chunk_part, _fmt_ts, _spread,
        analyze_audio, analysis_dir, audio_path, build_audio_timeline,
        extract_mono_wav, load_analysis, probe_audio, save_analysis,
        split_chunks, summarize_chunks,
    )


def _has_ffmpeg() -> bool:
    return shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None


def _write_wav(path: Path, seconds: float = 2.5, rate: int = 8000) -> Path:
    """Small mono 16-bit sine WAV; no ffmpeg required to generate."""
    frames = bytearray()
    for i in range(int(seconds * rate)):
        value = int(12000 * math.sin(2 * math.pi * 440 * (i / rate)))
        frames += value.to_bytes(2, 'little', signed=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    # pylint: disable=no-member  # wave stubs lack the write-mode members
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(bytes(frames))
    return path


def _seg(start: float, end: float, text: str = '', kind: str = 'summary'):
    """Timeline entry without importing Segment into every test."""
    return SimpleNamespace(start=start, end=end, text=text, kind=kind)


class _FakeLLM:
    """Minimal audio-capable LLM stand-in; records message content."""

    def __init__(self, text='Upbeat synth pop with a driving bassline.'):
        self.text = text
        self.calls = 0
        self.contents: list[list] = []

    def invoke(self, messages):
        """Record the message content and answer with the fixed text."""
        self.calls += 1
        self.contents.append(messages[0].content)
        return SimpleNamespace(content=self.text)


class AudioConfigTest(unittest.TestCase):
    """Config parsing needs no binaries."""

    def test_defaults(self):
        cfg = AudioConfig.from_mapping({})
        self.assertEqual(cfg.chunk_seconds, DEFAULT_CHUNK_SECONDS)
        self.assertEqual(cfg.chunk_seconds, 30.0)
        self.assertEqual(cfg.sample_rate, 16000)

    def test_chunk_clamped_to_encoder_window(self):
        low = AudioConfig.from_mapping({'chunk_seconds': 2})
        high = AudioConfig.from_mapping({'chunk_seconds': 120})
        self.assertGreaterEqual(low.chunk_seconds, CHUNK_MIN_SECONDS)
        self.assertLessEqual(high.chunk_seconds, CHUNK_MAX_SECONDS)

    def test_bad_values_fall_back(self):
        cfg = AudioConfig.from_mapping({'chunk_seconds': 'x', 'max_chunks': None,
                                        'sample_rate': 'nope'})
        self.assertEqual(cfg.chunk_seconds, DEFAULT_CHUNK_SECONDS)
        self.assertGreaterEqual(cfg.max_chunks, 1)
        self.assertGreaterEqual(cfg.sample_rate, 8000)

    def test_fingerprint_tracks_analysis_fields(self):
        base = AudioConfig().fingerprint()
        changed = AudioConfig.from_mapping({'chunk_seconds': 10}).fingerprint()
        self.assertNotEqual(base, changed)
        self.assertIn('"analysis_version": 1', base)

    def test_resolve_is_idempotent_and_reclamps(self):
        """Slider override path: set raw seconds, resolve re-clamps."""
        cfg = AudioConfig.from_mapping({'chunk_seconds': 10})
        cfg.chunk_seconds = 99          # slider wrote something out of range
        cfg.resolve()
        self.assertEqual(cfg.chunk_seconds, CHUNK_MAX_SECONDS)


class PureFunctionTest(unittest.TestCase):
    """No binaries, no IO."""

    def test_fmt_ts(self):
        self.assertEqual(_fmt_ts(0), '0:00')
        self.assertEqual(_fmt_ts(65), '1:05')
        self.assertEqual(_fmt_ts(3700), '1:01:40')

    def test_chunk_part_is_openai_standard(self):
        part = _chunk_part('QUJD')
        self.assertEqual(part['type'], 'input_audio')
        self.assertEqual(part['input_audio']['data'], 'QUJD')
        self.assertEqual(part['input_audio']['format'], 'wav')

    def test_spread_samples_evenly(self):
        chunks = [_seg(i * 10.0, (i + 1) * 10.0) for i in range(10)]
        picked = _spread(chunks, 4)
        self.assertEqual(len(picked), 4)
        self.assertEqual([c.start for c in picked], [0.0, 30.0, 60.0, 90.0])

    def test_spread_under_budget_is_identity(self):
        chunks = [_seg(0.0, 5.0)]
        self.assertIs(_spread(chunks, 8), chunks)

    def test_timeline_blocks_and_budget(self):
        analysis = AudioAnalysis(
            audio_id='a' * 32, name='song.mp3', size=1, duration=90.0,
            sample_rate=16000, channels=1, codec='mp3', config='cfg',
            overview='An energetic rock track.',
            segments=[SimpleNamespace(start=0.0, end=30.0, kind='summary',
                                      text='Guitars and drums start.'),
                      SimpleNamespace(start=30.0, end=60.0, kind='summary',
                                      text='Vocals enter, minor key.')],
        )
        blob = build_audio_timeline([analysis])
        self.assertIn('AUDIO: song.mp3', blob)
        self.assertIn('OVERVIEW: An energetic rock track.', blob)
        self.assertIn('[0:00-0:30] (audio) Guitars and drums start.', blob)
        self.assertIn('[0:30-1:00] (audio) Vocals enter, minor key.', blob)
        clipped = build_audio_timeline([analysis], budget_chars=60)
        self.assertLessEqual(len(clipped), 60)
        # Tail survives clipping (most recent context beats the start).
        self.assertIn('Vocals enter', clipped)

    def test_empty_analysis_builds_nothing(self):
        """An analysis with no segments and no overview is prompt-worthy=no."""
        bare = AudioAnalysis(audio_id='b' * 32, name='x.mp3', size=1,
                             duration=0.0, sample_rate=16000, channels=1,
                             codec='mp3', config='cfg')
        self.assertFalse(bare.has_content())
        self.assertEqual(build_audio_timeline([bare]), '')


class AudioPathTest(unittest.TestCase):
    """audio_path id/ext validation (no binaries)."""

    def test_audio_path_whitelists(self):
        root = tempfile.gettempdir()
        aid = 'a' * 32
        self.assertTrue(str(audio_path(root, aid, '.mp3'))
                        .endswith(f'audios/{aid}.mp3'))

    def test_bad_ids_and_exts_raise(self):
        with self.assertRaises(Exception):
            audio_path('/tmp', '../escape', '.mp3')
        with self.assertRaises(Exception):
            audio_path('/tmp', 'a' * 32, '.exe')
        with self.assertRaises(Exception):
            audio_path('/tmp', 'a' * 32, '.mp4')  # soundtracks bypass this


@unittest.skipUnless(_has_ffmpeg(), 'ffmpeg/ffprobe not installed')
class PipelineTest(unittest.TestCase):
    """Real ffmpeg round-trips against generated WAV fixtures.

    The fixture is 12 s so the clamped 5 s minimum chunk yields 3 natural
    chunks — enough to exercise multi-chunk splitting and max_chunks spread.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wav = _write_wav(self.root / 'tone.wav', seconds=12.0, rate=8000)
        self.short = _write_wav(self.root / 'short.wav', seconds=2.5,
                                rate=8000)

    def test_probe_reads_wav(self):
        meta = probe_audio(self.wav)
        self.assertEqual(meta.name, 'tone.wav')
        self.assertAlmostEqual(meta.duration, 12.0, delta=0.2)
        self.assertEqual(meta.sample_rate, 8000)
        self.assertEqual(meta.channels, 1)

    def test_probe_missing_file_raises(self):
        with self.assertRaises(Exception):
            probe_audio(self.root / 'nope.wav')

    def test_extract_mono_wav_resamples(self):
        out = extract_mono_wav(self.wav, self.root / 'mono.wav', 16000)
        meta = probe_audio(out)
        self.assertEqual(meta.sample_rate, 16000)
        self.assertEqual(meta.channels, 1)
        self.assertAlmostEqual(meta.duration, 12.0, delta=0.2)

    def test_split_chunks_spans_and_files(self):
        mono = extract_mono_wav(self.wav, self.root / 'mono.wav', 16000)
        spans = split_chunks(mono, self.root / 'chunks', 5.0, 12.0)
        self.assertEqual(len(spans), 3)
        self.assertEqual(spans[0].start, 0.0)
        self.assertEqual(spans[2].start, 10.0)
        self.assertLessEqual(spans[2].end, 12.0)
        files = sorted((self.root / 'chunks').glob('chunk_*.wav'))
        self.assertEqual(len(files), 3)

    def test_short_track_single_chunk(self):
        spans = split_chunks(self.short, self.root / 'one', 30.0, 2.5)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].start, 0.0)

    def test_analyze_audio_end_to_end(self):
        llm = _FakeLLM()
        cfg = AudioConfig.from_mapping({'chunk_seconds': 5, 'max_chunks': 2})
        analysis = analyze_audio(self.wav, str(self.root), llm=llm, cfg=cfg,
                                 audio_id='c' * 32, display_name='tone.wav')
        self.assertTrue(analysis.has_content())
        # 3 natural chunks clamped to max_chunks=2: even-spread budget keeps
        # intro and outro (indices 0 and 2).
        self.assertEqual(len(analysis.segments), 2)
        self.assertEqual(analysis.segments[0].start, 0.0)
        self.assertEqual(analysis.segments[-1].start, 10.0)
        self.assertEqual(analysis.overview, llm.text)
        # The wire content is OpenAI-standard: text + input_audio + text.
        first = llm.contents[0]
        kinds = [block.get('type') for block in first]
        self.assertEqual(kinds, ['text', 'input_audio', 'text'])
        audio_part = first[1]['input_audio']
        self.assertEqual(audio_part['format'], 'wav')
        self.assertTrue(audio_part['data'])
        self.assertIn('segment covering', first[2]['text'])
        # Cached second call: zero new LLM calls.
        again = analyze_audio(self.wav, str(self.root), llm=llm, cfg=cfg,
                              audio_id='c' * 32, display_name='tone.wav')
        self.assertEqual(llm.calls, len(analysis.segments) + 1)
        self.assertEqual(again.audio_id, analysis.audio_id)

    def test_analyze_without_llm_still_caches(self):
        analysis = analyze_audio(self.wav, str(self.root), llm=None,
                                 audio_id='d' * 32, display_name='tone.wav')
        self.assertFalse(analysis.has_content())
        cached = load_analysis(str(self.root), 'd' * 32, 'tone.wav',
                               analysis.size, AudioConfig())
        self.assertIsNotNone(cached)

    def test_config_change_invalidates_cache(self):
        llm = _FakeLLM()
        one = AudioConfig.from_mapping({'chunk_seconds': 5})
        analyze_audio(self.wav, str(self.root), llm=llm, cfg=one,
                      audio_id='e' * 32, display_name='tone.wav')
        two = AudioConfig.from_mapping({'chunk_seconds': 10})
        analyze_audio(self.wav, str(self.root), llm=llm, cfg=two,
                      audio_id='e' * 32, display_name='tone.wav')
        self.assertGreater(llm.calls, 1)  # fingerprint miss re-ran

    def test_summarize_chunks_survives_llm_failure(self):
        class _Boom:
            def invoke(self, messages):
                raise RuntimeError('server down')
        mono = extract_mono_wav(self.wav, self.root / 'mono.wav', 16000)
        spans = split_chunks(mono, self.root / 'chunks2', 5.0, 12.0)
        out = summarize_chunks('tone.wav', spans, _Boom(),
                               self.root / 'chunks2')
        self.assertEqual(len(out), 3)
        self.assertTrue(all('audio summary failed' in s.text for s in out))

    def test_analysis_cache_roundtrip(self):
        analysis = AudioAnalysis(
            audio_id='f' * 32, name='song.mp3', size=123, duration=60.0,
            sample_rate=16000, channels=1, codec='mp3',
            config=AudioConfig().fingerprint(),
            overview='An overview.',
            segments=[Segment(start=0.0, end=30.0, text='A chunk.',
                              kind='summary')],
        )
        save_analysis(str(self.root), analysis)
        raw = json.loads(
            (analysis_dir(str(self.root), 'f' * 32) / 'analysis.json')
            .read_text(encoding='utf-8'))
        self.assertEqual(raw['audio_id'], 'f' * 32)
        cached = load_analysis(str(self.root), 'f' * 32, 'song.mp3', 123,
                               AudioConfig())
        self.assertIsNotNone(cached)
        self.assertEqual(cached.overview, 'An overview.')
        # Name/size/config mismatch must miss.
        self.assertIsNone(load_analysis(str(self.root), 'f' * 32,
                                        'other.mp3', 123, AudioConfig()))
        self.assertIsNone(load_analysis(str(self.root), 'f' * 32, 'song.mp3',
                                        456, AudioConfig()))


if __name__ == '__main__':
    unittest.main()
