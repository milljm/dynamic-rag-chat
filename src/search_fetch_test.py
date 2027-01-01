"""Run with: python src/search_fetch_test.py"""
from __future__ import annotations

import os
import sys
import unittest

try:
    from .search_fetch import (
        MidTurnFeed,
        search_status,
        take_need_search,
        take_need_url,
        url_status,
    )
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from search_fetch import (
        MidTurnFeed,
        search_status,
        take_need_search,
        take_need_url,
        url_status,
    )


class TakeNeedSearchTest(unittest.TestCase):
    """Parse <NEED_SEARCH:query> out of a reply."""

    def test_strips_tag(self):
        vis, query = take_need_search(
            'Let me look that up.\n<NEED_SEARCH:NVDA share price>\n',
        )
        self.assertEqual(query, 'NVDA share price')
        self.assertEqual(vis, 'Let me look that up.')

    def test_no_tag(self):
        vis, query = take_need_search('just an answer')
        self.assertIsNone(query)
        self.assertEqual(vis, 'just an answer')

    def test_backticks_around_query_on_own_line(self):
        _, query = take_need_search('<NEED_SEARCH:`current python version`>')
        self.assertEqual(query, 'current python version')

    def test_placeholder_query_is_ignored(self):
        text = 'The tag looks like <NEED_SEARCH:query> when you explain it.'
        vis, query = take_need_search(text)
        self.assertIsNone(query)
        self.assertEqual(vis, text)

    def test_real_tag_after_placeholder(self):
        vis, query = take_need_search(
            'e.g. <NEED_SEARCH:query>\n<NEED_SEARCH:weather Tampa>\n',
        )
        self.assertEqual(query, 'weather Tampa')
        self.assertIn('<NEED_SEARCH:query>', vis)
        self.assertNotIn('weather Tampa>', vis)

    def test_inline_example_is_talk_not_fetch(self):
        text = 'emit `<NEED_SEARCH:latest news>` and then keep talking'
        vis, query = take_need_search(text)
        self.assertIsNone(query)
        self.assertEqual(vis, text)

    def test_gold_tag_is_not_a_search(self):
        vis, query = take_need_search('<NEED_GOLD:README.md>')
        self.assertIsNone(query)
        self.assertEqual(vis, '<NEED_GOLD:README.md>')


class TakeNeedUrlTest(unittest.TestCase):
    """Parse <NEED_URL:url> out of a reply."""

    def test_strips_tag(self):
        vis, url = take_need_url(
            'On it.\n<NEED_URL:https://example.com/post>\n',
        )
        self.assertEqual(url, 'https://example.com/post')
        self.assertEqual(vis, 'On it.')

    def test_no_tag(self):
        vis, url = take_need_url('just an answer')
        self.assertIsNone(url)
        self.assertEqual(vis, 'just an answer')

    def test_placeholder_url_is_ignored(self):
        text = 'The tag looks like <NEED_URL:url> when you explain it.'
        vis, url = take_need_url(text)
        self.assertIsNone(url)
        self.assertEqual(vis, text)

    def test_non_http_value_is_ignored(self):
        text = 'Then <NEED_URL:example.com/page> on its own line.'
        vis, url = take_need_url(text)
        self.assertIsNone(url)
        self.assertEqual(vis, text)

    def test_real_tag_after_placeholder(self):
        vis, url = take_need_url(
            'e.g. <NEED_URL:link>\n<NEED_URL:https://docs.dev/api>\n',
        )
        self.assertEqual(url, 'https://docs.dev/api')
        self.assertIn('<NEED_URL:link>', vis)
        self.assertNotIn('docs.dev/api>', vis)

    def test_search_tag_is_not_a_url(self):
        vis, url = take_need_url('<NEED_SEARCH:NVDA share price>')
        self.assertIsNone(url)
        self.assertEqual(vis, '<NEED_SEARCH:NVDA share price>')


class MidTurnFeedTest(unittest.TestCase):
    """Hold back NEED_GOLD / NEED_SEARCH across chunks."""

    def test_split_search_tag(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('Lead in.\n<NEED_')
        self.assertFalse(hit)
        self.assertEqual(a, 'Lead in.\n')
        b, hit = feed.feed('SEARCH:NVDA price>\n')
        self.assertTrue(hit)
        self.assertEqual(b, '')
        self.assertEqual(feed.kind, 'search')
        self.assertEqual(feed.query, 'NVDA price')

    def test_split_gold_still_works(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('Lead in.\n<NEED_')
        self.assertFalse(hit)
        self.assertEqual(a, 'Lead in.\n')
        b, hit = feed.feed('GOLD:prompt_manager.py>\n')
        self.assertTrue(hit)
        self.assertEqual(b, '')
        self.assertEqual(feed.kind, 'gold')
        self.assertEqual(feed.filename, 'prompt_manager.py')

    def test_need_prefix_does_not_leak_before_kind_is_known(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('<need_s')
        self.assertFalse(hit)
        self.assertEqual(a, '')
        b, hit = feed.feed('earch:tampa weather>\n')
        self.assertTrue(hit)
        self.assertEqual(b, '')
        self.assertEqual(feed.query, 'tampa weather')

    def test_search_inside_reasoning_text(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('need a price\n')
        self.assertFalse(hit)
        b, hit = feed.feed('<NEED_SEARCH:AAPL>')
        self.assertFalse(hit)
        c = feed.flush()
        self.assertEqual(feed.kind, 'search')
        self.assertEqual(feed.query, 'AAPL')
        self.assertEqual((a + b + c).strip(), 'need a price')

    def test_placeholder_does_not_complete(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('copy this: <NEED_SEARCH:query>')
        self.assertFalse(hit)
        self.assertIsNone(feed.kind)
        self.assertEqual(a + feed.flush(), 'copy this: <NEED_SEARCH:query>')

    def test_inline_cookbook_example_does_not_fetch(self):
        feed = MidTurnFeed()
        text = 'search tags like `<NEED_SEARCH:latest news>`'
        a, hit = feed.feed(text)
        self.assertFalse(hit)
        self.assertIsNone(feed.kind)
        self.assertEqual(a + feed.flush(), text)

    def test_false_angle(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('x < 3 and y > 4')
        self.assertFalse(hit)
        self.assertEqual(a + feed.flush(), 'x < 3 and y > 4')

    def test_split_url_tag(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('Lead in.\n<NEED_')
        self.assertFalse(hit)
        self.assertEqual(a, 'Lead in.\n')
        b, hit = feed.feed('URL:https://example.com/a>\n')
        self.assertTrue(hit)
        self.assertEqual(b, '')
        self.assertEqual(feed.kind, 'url')
        self.assertEqual(feed.url, 'https://example.com/a')

    def test_need_url_prefix_does_not_leak(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('<need_u')
        self.assertFalse(hit)
        self.assertEqual(a, '')
        b, hit = feed.feed('rl:https://x.dev/y>\n')
        self.assertTrue(hit)
        self.assertEqual(b, '')
        self.assertEqual(feed.url, 'https://x.dev/y')

    def test_url_inside_reasoning_text(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('reading that now\n')
        self.assertFalse(hit)
        b, hit = feed.feed('<NEED_URL:https://example.com/z>')
        self.assertFalse(hit)
        c = feed.flush()
        self.assertEqual(feed.kind, 'url')
        self.assertEqual(feed.url, 'https://example.com/z')
        self.assertEqual((a + b + c).strip(), 'reading that now')

    def test_placeholder_url_does_not_complete(self):
        feed = MidTurnFeed()
        a, hit = feed.feed('copy this: <NEED_URL:url>')
        self.assertFalse(hit)
        self.assertIsNone(feed.kind)
        self.assertEqual(a + feed.flush(), 'copy this: <NEED_URL:url>')


class SearchStatusTest(unittest.TestCase):
    """Status line for Searching web."""

    def test_empty(self):
        self.assertEqual(search_status([]), 'Searching web…')

    def test_lists_query(self):
        self.assertIn('NVDA', search_status(['NVDA share price']))


class UrlStatusTest(unittest.TestCase):
    """Status line for Reading page."""

    def test_empty(self):
        self.assertEqual(url_status([]), 'Reading page…')

    def test_lists_url(self):
        self.assertIn('example.com', url_status(['https://example.com/a']))

    def test_long_list_is_clipped(self):
        long_url = 'https://example.com/' + 'a' * 100
        out = url_status([long_url])
        self.assertLessEqual(len(out), 60)
        self.assertTrue(out.endswith('...]'))


if __name__ == '__main__':
    unittest.main()
