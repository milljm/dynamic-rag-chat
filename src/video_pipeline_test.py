"""Tests for the video attachment pipeline (ffmpeg-gated where needed)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import src.video_pipeline as _vp
    from src.video_pipeline import (
        DEFAULT_BATCH_FRAMES, Segment, TIMELINE_SPAN_SECONDS, VideoAnalysis,
        VideoConfig, VideoPipelineError, _filter_chain, _fmt_ts,
        _frame_timestamps, analyze_video, build_timeline, extract_frames,
        key_frame_data_urls, load_analysis, poster_data_url, probe_video,
        save_analysis, video_path,
    )
except ImportError:  # direct run
    import video_pipeline as _vp  # type: ignore
    from video_pipeline import (  # type: ignore
        DEFAULT_BATCH_FRAMES, Segment, TIMELINE_SPAN_SECONDS, VideoAnalysis,
        VideoConfig, VideoPipelineError, _filter_chain, _fmt_ts,
        _frame_timestamps, analyze_video, build_timeline, extract_frames,
        key_frame_data_urls, load_analysis, poster_data_url, probe_video,
        save_analysis, video_path,
    )


def _has_ffmpeg() -> bool:
    return shutil.which('ffmpeg') is not None and shutil.which('ffprobe') is not None


class _FakeLLM:
    """Minimal vision-capable LLM stand-in."""

    def __init__(self, text='A red cube rotates on a table.'):
        self.text = text
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content=self.text)


class VideoConfigTest(unittest.TestCase):
    """Config parsing needs no binaries."""

    def test_defaults_survive_empty_mapping(self):
        cfg = VideoConfig.from_mapping({})
        self.assertEqual(cfg.mode, 'time')
        self.assertTrue(cfg.transcribe)

    def test_bad_values_fall_back(self):
        cfg = VideoConfig.from_mapping({
            'mode': 'nope', 'every_n_seconds': 'x', 'max_frames': None,
            'frame_height': 10, 'scene_threshold': 99,
        })
        self.assertEqual(cfg.mode, 'time')
        self.assertEqual(cfg.every_n_seconds, 5.0)
        self.assertGreaterEqual(cfg.frame_height, 112)
        self.assertLessEqual(cfg.scene_threshold, 1.0)

    def test_fingerprint_tracks_analysis_fields(self):
        base = VideoConfig().fingerprint()
        changed = VideoConfig.from_mapping({'max_frames': 9}).fingerprint()
        silent = VideoConfig.from_mapping({'transcribe': False}).fingerprint()
        self.assertNotEqual(base, changed)
        self.assertNotEqual(base, silent)

    def test_fingerprint_carries_sampler_version(self):
        # v2 fixed the fps filter; old caches (no version) must not hit.
        self.assertIn('"sampler_version": 2', VideoConfig().fingerprint())

    def test_time_mode_derives_batch_from_interval(self):
        """Slider=1s -> ~3s of video per timeline line, not 10-frame batches.

        Regression: batch_frames defaulted to 10, so 1s sampling still gave
        the answering model one paragraph per ~10 seconds (the 'only 12
        frames in a 1:54 video' report — they were 12 batch summaries).
        """
        cfg = VideoConfig.from_mapping({'every_n_seconds': 1})
        self.assertEqual(cfg.batch_frames,
                         round(TIMELINE_SPAN_SECONDS / 1))
        self.assertEqual(cfg.batch_frames, 3)

    def test_explicit_batch_frames_pin_wins(self):
        cfg = VideoConfig.from_mapping({'every_n_seconds': 1,
                                        'batch_frames': 7})
        self.assertEqual(cfg.batch_frames, 7)

    def test_resolve_reruns_after_slider_override(self):
        """_video_config derives again once the slider overrides the yaml."""
        cfg = VideoConfig.from_mapping({})          # default 5s -> batch 1
        self.assertEqual(cfg.batch_frames, 1)
        cfg.every_n_seconds = 1                     # slider override
        cfg.resolve()
        self.assertEqual(cfg.batch_frames, 3)

    def test_derived_batch_skips_nth_scene_modes(self):
        # Irregular frame spacing: only time mode derives.
        for mode in ('nth', 'scene'):
            cfg = VideoConfig.from_mapping({'mode': mode,
                                            'every_n_seconds': 1})
            self.assertEqual(cfg.batch_frames, DEFAULT_BATCH_FRAMES, mode)

    def test_derived_batch_changes_fingerprint(self):
        # Effective batch lands in the cache key: old 10-frame-batch
        # analyses must re-run under the finer timeline granularity.
        derived = VideoConfig.from_mapping({'every_n_seconds': 1})
        self.assertNotEqual(derived.fingerprint(), VideoConfig().fingerprint())


class PureFunctionTest(unittest.TestCase):
    def test_fmt_ts(self):
        self.assertEqual(_fmt_ts(0), '0:00')
        self.assertEqual(_fmt_ts(75), '1:15')
        self.assertEqual(_fmt_ts(3675), '1:01:15')

    def test_frame_timestamps_parses_showinfo(self):
        stderr = ("[Parsed_showinfo_2 @ 0x1] n:   0 pts_time:0 pts:0\n"
                  "[Parsed_showinfo_2 @ 0x1] n:   1 pts_time:1.5 pts:135\n")
        self.assertEqual(_frame_timestamps(stderr), [0.0, 1.5])

    def test_filter_chain_time_is_interval_not_rate(self):
        # every_n_seconds=5 must sample one frame every FIVE seconds
        # (fps=1/5), not five frames per second (fps=5).
        cfg = VideoConfig(every_n_seconds=5, max_frames=120)
        meta = SimpleNamespace(duration=114, fps=30)
        chain = _filter_chain(cfg, meta)
        self.assertTrue(chain.startswith('fps=1/5,'), chain)

    def test_filter_chain_time_caps_long_videos(self):
        cfg = VideoConfig(every_n_seconds=2, max_frames=10)
        meta = SimpleNamespace(duration=600, fps=30)
        chain = _filter_chain(cfg, meta)
        # 600s/10 frames -> interval stretches to 60s -> rate 1/60.
        self.assertTrue(chain.startswith('fps=1/60,'), chain)

    def test_filter_chain_nth_and_scene(self):
        meta = SimpleNamespace(duration=10, fps=10)
        nth = _filter_chain(VideoConfig(mode='nth', max_frames=5), meta)
        self.assertIn('select=not(mod(n\\,20))', nth)
        scene = _filter_chain(
            VideoConfig(mode='scene', scene_threshold=0.4), meta)
        self.assertIn('select=gt(scene\\,0.4)', scene)

    def test_video_path_rejects_bad_id(self):
        with self.assertRaises(VideoPipelineError):
            video_path('/tmp', '../evil', '.mp4')
        with self.assertRaises(VideoPipelineError):
            video_path('/tmp', 'deadbeef', '.exe')

    def test_build_timeline_orders_and_clips(self):
        analysis = VideoAnalysis(
            video_id='vid', name='demo.mp4', size=1, duration=12.0, fps=10,
            width=320, height=240, codec='h264', config='x',
            overview='A demo clip.',
            segments=[
                SimpleNamespace(start=6, end=12, text='second half',
                                kind='summary', frame_files=[]),
                SimpleNamespace(start=1, end=2.5, text='hello there',
                                kind='transcript', frame_files=[]),
            ],
        )
        blob = build_timeline([analysis])
        self.assertIn('VIDEO: demo.mp4', blob)
        self.assertIn('OVERVIEW: A demo clip.', blob)
        self.assertIn('(spoken) hello there', blob)
        self.assertIn('(visual) second half', blob)
        self.assertLess(blob.index('0:01'), blob.index('0:06'))
        tiny = build_timeline([analysis], budget_chars=40)
        self.assertLessEqual(len(tiny), 40)

    def test_analysis_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            analysis = VideoAnalysis(
                video_id='abc123', name='demo.mp4', size=42, duration=3.0,
                fps=10.0, width=320, height=240, codec='h264',
                config=VideoConfig().fingerprint(),
                segments=[Segment(start=0.0, end=3.0, text='hi',
                                  kind='summary',
                                  frame_files=['frame_00001.jpg'])],
                overview='done',
            )
            save_analysis(tmp, analysis)
            loaded = load_analysis(tmp, 'abc123', 'demo.mp4', 42,
                                   VideoConfig())
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.overview, 'done')
            self.assertEqual(loaded.segments[0].frame_files,
                             ['frame_00001.jpg'])
            # Any drift (name, size, config) invalidates the cache.
            self.assertIsNone(load_analysis(tmp, 'abc123', 'other.mp4', 42,
                                            VideoConfig()))
            self.assertIsNone(load_analysis(tmp, 'abc123', 'demo.mp4', 43,
                                            VideoConfig()))


@unittest.skipUnless(_has_ffmpeg(), 'ffmpeg/ffprobe not installed')
class FfmpegIntegrationTest(unittest.TestCase):
    """Real probe/extract/analyze against a generated 3s test clip."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.vector_dir = self.tmp.name
        self.video = os.path.join(self.tmp.name, 'demo.mp4')
        subprocess.run(
            ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
             '-f', 'lavfi', '-i',
             'testsrc=duration=3:size=320x240:rate=10',
             '-pix_fmt', 'yuv420p', '-y', self.video],
            check=True, capture_output=True,
        )

    def test_probe_video(self):
        meta = probe_video(self.video)
        self.assertEqual(meta.name, 'demo.mp4')
        self.assertAlmostEqual(meta.duration, 3.0, delta=0.3)
        self.assertEqual(meta.width, 320)
        self.assertEqual(meta.codec, 'h264')
        self.assertGreater(meta.size, 0)

    def test_extract_frames_time_mode(self):
        cfg = VideoConfig(every_n_seconds=1, max_frames=10)
        out = os.path.join(self.tmp.name, 'frames')
        frames = extract_frames(self.video, out, cfg)
        self.assertGreaterEqual(len(frames), 2)
        self.assertLessEqual(len(frames), 4)
        stamps = [f.timestamp for f in frames]
        self.assertEqual(stamps, sorted(stamps))
        for frame in frames:
            self.assertTrue(os.path.isfile(frame.path))

    def test_extract_frames_nth_mode(self):
        cfg = VideoConfig(mode='nth', max_frames=4)
        frames = extract_frames(self.video,
                                os.path.join(self.tmp.name, 'frames2'), cfg)
        self.assertGreaterEqual(len(frames), 2)

    def test_extract_frames_interval_semantics(self):
        """every_n_seconds=2 on 8s -> ~4 frames spanning the WHOLE video.

        Regression for the fps-inversion bug: fps=2 would emit 16 frames
        all inside the first max_frames-seconds of the clip.
        """
        video = os.path.join(self.tmp.name, 'eight.mp4')
        subprocess.run(
            ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
             '-f', 'lavfi', '-i', 'testsrc=duration=8:size=320x240:rate=10',
             '-pix_fmt', 'yuv420p', '-y', video],
            check=True, capture_output=True,
        )
        cfg = VideoConfig(every_n_seconds=2, max_frames=50)  # cap can't mask
        frames = extract_frames(video, os.path.join(self.tmp.name, 'frames3'),
                                cfg)
        stamps = [f.timestamp for f in frames]
        self.assertLessEqual(len(frames), 6, stamps)   # bug would emit 16
        self.assertGreaterEqual(len(frames), 3, stamps)
        self.assertEqual(stamps, sorted(stamps))
        # Coverage: the LAST frame must sit deep into the clip, not in the
        # first quarter (bug signature: stamps[-1] <= 2s here).
        self.assertGreaterEqual(stamps[-1], 5.0, stamps)

    def test_analyze_video_and_cache(self):
        llm = _FakeLLM()
        cfg = VideoConfig(transcribe=False, every_n_seconds=1,
                          max_frames=6, batch_frames=2)
        analysis = analyze_video(self.video, self.vector_dir, llm=llm,
                                 cfg=cfg, video_id='feedface123')
        self.assertEqual(analysis.video_id, 'feedface123')
        self.assertGreaterEqual(len(analysis.segments), 1)
        self.assertTrue(all(s.kind == 'summary' for s in analysis.segments))
        self.assertTrue(analysis.overview)
        cache = (Path(self.vector_dir) / 'uploads' / 'videos' /
                 'feedface123' / 'analysis.json')
        self.assertTrue(cache.is_file())
        with open(cache, encoding='utf-8') as handle:
            payload = json.load(handle)
        self.assertEqual(payload['name'], 'demo.mp4')
        # Cached second run: no new LLM calls, same content.
        calls_before = llm.calls
        again = analyze_video(self.video, self.vector_dir, llm=llm, cfg=cfg,
                              video_id='feedface123')
        self.assertEqual(again.overview, analysis.overview)
        self.assertEqual(llm.calls, calls_before)

    def test_analyze_without_llm_no_segments(self):
        cfg = VideoConfig(transcribe=False, every_n_seconds=2, max_frames=4)
        analysis = analyze_video(self.video, self.vector_dir, llm=None,
                                 cfg=cfg, video_id='cafe0001')
        # No LLM and no audio track -> no segments, no crash.
        self.assertEqual(analysis.segments, [])
        self.assertFalse(analysis.has_content())

    def test_transcription_failure_is_surfaced(self):
        """Missing faster-whisper must not silently drop the transcript.

        The old behavior swallowed the VideoPipelineError into an empty
        transcript with no user-visible note (the 'LLM has no access to
        spoken audio' report); now a progress note must be emitted and the
        visual pipeline must still complete.
        """
        notes: list[str] = []
        cfg = VideoConfig(transcribe=True, every_n_seconds=1,
                          max_frames=4, batch_frames=2)
        with mock.patch.object(_vp, '_whisper_model',
                               side_effect=VideoPipelineError(
                                   'faster-whisper is not installed')):
            analysis = analyze_video(self.video, self.vector_dir,
                                     llm=_FakeLLM(), cfg=cfg,
                                     video_id='deadbeef01',
                                     progress=notes.append)
        self.assertTrue(any('Transcription unavailable' in n for n in notes),
                        notes)
        self.assertTrue(all(s.kind == 'summary'
                            for s in analysis.segments), notes)
        self.assertGreaterEqual(len(analysis.segments), 1)

    def test_poster_and_key_frames(self):
        cfg = VideoConfig(transcribe=False, every_n_seconds=1, max_frames=6,
                          batch_frames=3)
        analysis = analyze_video(self.video, self.vector_dir, llm=_FakeLLM(),
                                 cfg=cfg, video_id='beef0001')
        poster = poster_data_url(self.video)
        self.assertTrue(poster.startswith('data:image/jpeg;base64,'))
        thumbs = key_frame_data_urls(analysis, self.vector_dir)
        self.assertGreaterEqual(len(thumbs), 1)
        self.assertTrue(all(t.startswith('data:image/jpeg;base64,')
                            for t in thumbs))


if __name__ == '__main__':
    unittest.main()
