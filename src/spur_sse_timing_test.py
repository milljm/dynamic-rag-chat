"""Run with: python src/spur_sse_timing_test.py"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# spur-server.py has a hyphen in its name — load it via importlib. Both
# spur-server.py and chat.py are import-safe (everything happens under
# `if __name__ == '__main__'`).
_spec = importlib.util.spec_from_file_location('spur_server', ROOT / 'spur-server.py')
spur_server = importlib.util.module_from_spec(_spec)
sys.modules['spur_server'] = spur_server
_spec.loader.exec_module(spur_server)

SLEEP = 0.35  # fake agent-op duration; generous margin for slow CI machines


class FakeLLM:
    model_name = 'fake-model'


class FakeOpts:
    assistant_mode = True


class FakeRenderer:
    """Just enough renderer for _iter_sse_chunks: scripted segments and a
    run_need_search that burns real time."""

    def __init__(self, segments, search_sleep=0.0):
        self.llm = FakeLLM()
        self.opts = FakeOpts()
        self.segments = list(segments)
        self.search_sleep = search_sleep
        self.searches: list[str] = []
        self.last_finish_reason = ''
        self.state = None  # _reset_renderer_think tolerates None

    def stream_response(self, packed):
        segment = self.segments.pop(0)
        for text in segment:
            # ThinkFeed.chunk_text reads .content off LangChain chunks.
            yield SimpleNamespace(content=text)

    def run_need_search(self, documents, value):
        self.searches.append(value)
        if self.search_sleep:
            time.sleep(self.search_sleep)
        return True

    def get_messages(self, meta, documents):
        return ['packed']

    def packed_prompt_tokens(self, packed):
        return 10

    def response_count(self, text):
        return len(text.split())


def run_turn(renderer):
    stats: dict = {}
    documents: dict = {}
    frames = list(
        spur_server._iter_sse_chunks(renderer, 'packed', documents, stats, meta={})
    )
    usage = None
    for frame in frames:
        if frame.startswith(b'data: {"type": "usage"'):
            usage = json.loads(frame[len('data: '):])
    return stats, usage


class SseTimingTest(unittest.TestCase):
    """Mid-turn NEED_SEARCH must pause the generation clock."""

    def test_search_turn_excludes_agent_time_from_gen(self):
        renderer = FakeRenderer(
            [
                ['Answer one.\n', '<NEED_SEARCH:tokyo weather>\n'],
                ['Answer two continues here.\n'],
            ],
            search_sleep=SLEEP,
        )
        t0 = time.time()
        stats, usage = run_turn(renderer)
        wall = time.time() - t0

        # The resume actually happened.
        self.assertEqual(renderer.searches, ['tokyo weather'])
        self.assertEqual(stats['searched'], ['tokyo weather'])
        self.assertIn('Answer two', stats['answer'])

        # Wall clock paid the sleep; gen did not.
        self.assertGreater(wall, SLEEP, 'fake search did not run')
        self.assertLess(
            stats['gen'], SLEEP,
            f"gen={stats['gen']:.3f}s includes the agent-op sleep",
        )
        self.assertGreater(
            usage['agentTime'], SLEEP * 0.8,
            'usage frame must carry the paused agent time',
        )

    def test_search_turn_keeps_first_segment_ttft(self):
        # Regression: `first` used to be reset on resume, overwriting ttft
        # with time-to-first-token of the LAST segment (search included).
        renderer = FakeRenderer(
            [
                ['Answer one.\n', '<NEED_SEARCH:tokyo weather>\n'],
                ['Answer two continues here.\n'],
            ],
            search_sleep=SLEEP,
        )
        stats, _ = run_turn(renderer)
        self.assertLess(
            stats['ttft'], SLEEP,
            f"ttft={stats['ttft']:.3f}s was overwritten with the resumed "
            'segment timing (agent sleep included)',
        )

    def test_plain_turn_has_zero_agent_time(self):
        renderer = FakeRenderer([['Just a plain reply.\n']])
        stats, usage = run_turn(renderer)
        self.assertEqual(stats['searched'], [])
        self.assertEqual(usage['agentTime'], 0)
        # gen ≈ wall for a turn with no agent ops (small overhead allowed).
        self.assertLess(stats['gen'], 1.0)
        self.assertIn('plain reply', stats['answer'])


if __name__ == '__main__':
    unittest.main()
