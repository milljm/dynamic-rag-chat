"""Run with: python src/chat_history_test.py

Avoid `python -m src.chat_history_test` — src/__init__.py imports langchain.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

try:
    from .chat_utils import (
        HISTORY_JSON,
        HISTORY_VERSION,
        load_history_from_dir,
        _atomic_write_json,
        _read_json_dict,
        CommonUtils,
        append_turn,
        drop_last_assistant,
        edit_user_turn,
        last_user_text,
        collect_rag_entry_refs,
        parse_rag_entry_ref,
        purge_rag_entries,
        rebranch_rag_entry_refs,
        remember_rag_entry_ids,
        reserve_ai_rag_entry,
        stamp_user_rag_entry_ids,
    )
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from chat_utils import (
        HISTORY_JSON,
        HISTORY_VERSION,
        load_history_from_dir,
        _atomic_write_json,
        _read_json_dict,
        CommonUtils,
        append_turn,
        drop_last_assistant,
        edit_user_turn,
        last_user_text,
        collect_rag_entry_refs,
        parse_rag_entry_ref,
        purge_rag_entries,
        rebranch_rag_entry_refs,
        remember_rag_entry_ids,
        reserve_ai_rag_entry,
        stamp_user_rag_entry_ids,
    )


def _hist(**extra):
    data = {
        'story': [{'role': 'user', 'content': 'hi'}],
        'assistant': [],
        'current': 'story',
        'branch_modes': {},
        'assistant_mode': False,
    }
    data.update(extra)
    return data


class ChatHistoryJsonTest(unittest.TestCase):
    """JSON history roundtrip."""

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, HISTORY_JSON)
            payload = _hist()
            _atomic_write_json(path, payload)
            loaded = load_history_from_dir(tmp)
            self.assertEqual(loaded['story'][0]['content'], 'hi')
            self.assertEqual(loaded['version'], HISTORY_VERSION)
            self.assertIsInstance(_read_json_dict(path), dict)

    def test_corrupt_json_falls_back_to_bak(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, HISTORY_JSON)
            _atomic_write_json(path, _hist(story=[{'role': 'user', 'content': 'old'}]))
            _atomic_write_json(path, _hist(story=[{'role': 'user', 'content': 'ok'}]))
            with open(path, 'w', encoding='utf-8') as handle:
                handle.write('{truncated')
            loaded = load_history_from_dir(tmp)
            self.assertEqual(loaded['story'][0]['content'], 'old')

    def test_rejects_list_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, HISTORY_JSON)
            with open(path, 'w', encoding='utf-8') as handle:
                json.dump([1, 2, 3], handle)
            self.assertIsNone(load_history_from_dir(tmp))

    def test_assistant_reasoning_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = _hist()
            payload['story'].append({
                'role': 'assistant',
                'content': 'Hello.',
                'reasoning': 'The user said hi; greet them.',
            })
            path = os.path.join(tmp, HISTORY_JSON)
            _atomic_write_json(path, payload)
            loaded = load_history_from_dir(tmp)
            asst = loaded['story'][-1]
            self.assertEqual(asst['reasoning'], 'The user said hi; greet them.')
            self.assertEqual(asst['content'], 'Hello.')

    def test_concurrent_writes_leave_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, HISTORY_JSON)
            _atomic_write_json(path, _hist(story=[]))

            def write(i):
                _atomic_write_json(path, _hist(
                    story=[{'role': 'user', 'content': f'turn-{i}'}],
                ))

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(write, range(24)))
            loaded = load_history_from_dir(tmp)
            self.assertIsInstance(loaded, dict)
            self.assertTrue(loaded['story'][0]['content'].startswith('turn-'))
            self.assertFalse(any(
                name.endswith('.tmp') for name in os.listdir(tmp)
                if not name.endswith('.lock')
            ))


class AttachmentHelpersTest(unittest.TestCase):
    """History lines and attachment bookkeeping."""

    def test_history_line_includes_filenames(self):
        line = CommonUtils.history_line({
            'role': 'user',
            'content': 'what does this do?',
            'attachments': [{'name': 'spur-server.py', 'kind': 'text'}],
        })
        self.assertIn('USER: what does this do?', line)
        self.assertIn('[attached: spur-server.py]', line)

    def test_history_line_plain(self):
        line = CommonUtils.history_line({'role': 'assistant', 'content': 'hi'})
        self.assertEqual(line, 'AI: hi')

    def test_record_attachment(self):
        docs = {}
        CommonUtils.record_attachment(docs, 'a.py', text='print(1)', kind='text')
        CommonUtils.record_attachment(docs, 'pic.png', kind='image')
        self.assertEqual(len(docs['attachment_texts']), 2)
        self.assertEqual(docs['attachment_texts'][0]['name'], 'a.py')
        self.assertEqual(docs['attachment_texts'][1]['kind'], 'image')

    def test_extract_filenames(self):
        names = CommonUtils.extract_filenames(
            'look at spur-server.py and README.md please',
        )
        self.assertEqual(names, ['spur-server.py', 'readme.md'])
        self.assertEqual(CommonUtils.extract_filenames('no files here'), [])
        self.assertIn('chat_history.json', CommonUtils.extract_filenames(
            'the chat_history.json dump',
        ))
        self.assertEqual(CommonUtils.extract_filenames('python 3.13 rocks'), [])

    def test_collect_filenames_from_dicts_and_paths(self):
        names = CommonUtils.collect_filenames(
            [{'name': 'spur-server.py', 'text': 'SECRET'}],
            [{'name': 'notes.md'}],
            ['/tmp/vector/README.md', 'notes.md'],
        )
        self.assertEqual(names, ['spur-server.py', 'notes.md', 'README.md'])

    def test_preprocessor_payload_keeps_names_drops_bodies(self):
        docs = {
            'user_query': 'what does this do?',
            'dynamic_files': '\n--- spur-server.py ---\n\nSECRET_BODY\n',
            'dynamic_images': ['iVBORw0KGgo='],
            'gold_documents': 'GOLD DUMP',
            'attachment_texts': [{
                'name': 'spur-server.py',
                'text': 'SECRET_BODY',
                'kind': 'text',
            }],
            'chat_history': [{
                'role': 'user',
                'content': 'look at this',
                'attachments': [{
                    'name': 'old.py',
                    'text': 'PREVIOUS_SECRET',
                    'kind': 'text',
                }],
            }, {
                'role': 'assistant',
                'content': 'ok',
            }],
        }
        slim = CommonUtils.preprocessor_payload(docs)
        blob = str(slim)
        self.assertNotIn('SECRET_BODY', blob)
        self.assertNotIn('PREVIOUS_SECRET', blob)
        self.assertNotIn('GOLD DUMP', blob)
        self.assertNotIn('iVBORw0KGgo=', blob)
        self.assertEqual(slim['attached_filenames'], 'spur-server.py')
        self.assertEqual(slim['dynamic_files'], '')
        self.assertEqual(slim['dynamic_images'], [])
        self.assertIn('[attached: old.py]', slim['chat_history'])
        self.assertIn('what does this do?', slim['user_query'])
        # Original documents must keep the bodies for the generator.
        self.assertIn('SECRET_BODY', docs['dynamic_files'])
        self.assertEqual(docs['attachment_texts'][0]['text'], 'SECRET_BODY')


class HistoryTurnOpsTest(unittest.TestCase):
    """Regenerate / edit helpers must not drop user turns."""

    def test_drop_last_assistant_keeps_user(self):
        msgs = [
            {'role': 'user', 'content': 'q1'},
            {'role': 'assistant', 'content': 'a1'},
            {'role': 'user', 'content': 'q2'},
            {'role': 'assistant', 'content': 'a2'},
        ]
        self.assertTrue(drop_last_assistant(msgs))
        self.assertEqual([m['role'] for m in msgs], ['user', 'assistant', 'user'])
        self.assertEqual(last_user_text(msgs), 'q2')
        self.assertFalse(drop_last_assistant(msgs))

    def test_drop_last_assistant_old_string_keeps_user(self):
        msgs = ['USER: hello\n\nAI: hi there\n\n']
        self.assertTrue(drop_last_assistant(msgs))
        self.assertIn('USER: hello', msgs[-1])
        self.assertNotIn('AI:', msgs[-1])
        self.assertEqual(last_user_text(msgs), 'hello')

    def test_append_turn_regenerate_does_not_duplicate_user(self):
        msgs = [
            {'role': 'user', 'content': 'q1'},
            {'role': 'assistant', 'content': 'a1'},
            {'role': 'user', 'content': 'q2'},
            {'role': 'assistant', 'content': 'old'},
        ]
        append_turn(msgs, 'q2', 'new', extra={'ragIds': ['notes.md']}, regenerate=True)
        self.assertEqual([m['role'] for m in msgs], [
            'user', 'assistant', 'user', 'assistant',
        ])
        self.assertEqual(msgs[-2]['content'], 'q2')
        self.assertEqual(msgs[-1]['content'], 'new')
        self.assertEqual(msgs[-1]['ragIds'], ['notes.md'])

    def test_edit_user_turn_truncates_later(self):
        msgs = [
            {'role': 'user', 'content': 'q1'},
            {'role': 'assistant', 'content': 'a1'},
            {'role': 'user', 'content': 'q2'},
            {'role': 'assistant', 'content': 'a2'},
        ]
        out = edit_user_turn(msgs, 1, 'q1-edit')
        self.assertIsNotNone(out)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['content'], 'q1-edit')


class RagEntryIdsTest(unittest.TestCase):
    """Per-turn Chroma parent ids must round-trip and skip gold."""

    def test_parse_skips_gold(self):
        self.assertEqual(
            parse_rag_entry_ref('story_user_documents:abc'),
            ('story_user_documents', 'abc'),
        )
        self.assertIsNone(parse_rag_entry_ref('gold_documents:abc'))
        self.assertIsNone(parse_rag_entry_ref('assistant_gold_documents:abc'))
        self.assertIsNone(parse_rag_entry_ref('not-a-ref'))

    def test_collect_from_user_and_assistant(self):
        msgs = [
            {
                'role': 'user',
                'content': 'q',
                'ragEntryIds': ['story_user_documents:u1'],
            },
            {
                'role': 'assistant',
                'content': 'a',
                'ragEntryIds': [
                    'story_ai_documents:a1',
                    'gold_documents:g1',
                    'story_ai_documents:a1',
                ],
            },
        ]
        self.assertEqual(
            collect_rag_entry_refs(msgs),
            [
                ('story_user_documents', 'u1'),
                ('story_ai_documents', 'a1'),
            ],
        )

    def test_purge_calls_delete_grouped(self):
        seen = []

        class FakeRag:
            def purge_entry_refs(self, refs):
                seen.append(list(refs))
                return len(refs)

        msgs = [
            {'role': 'assistant', 'ragEntryIds': ['story_ai_documents:a1']},
            {'role': 'user', 'ragEntryIds': ['story_user_documents:u1']},
        ]
        self.assertEqual(purge_rag_entries(FakeRag(), msgs), 2)
        self.assertEqual(
            seen,
            [[
                ('story_ai_documents', 'a1'),
                ('story_user_documents', 'u1'),
            ]],
        )
        self.assertEqual(purge_rag_entries(None, msgs), 0)

    def test_stamp_user_and_reserve_ai(self):
        docs = {}
        refs = reserve_ai_rag_entry(docs, 'story_ai_documents')
        self.assertEqual(len(refs), 1)
        self.assertTrue(refs[0].startswith('story_ai_documents:'))
        self.assertEqual(docs['ai_rag_collection'], 'story_ai_documents')
        self.assertEqual(len(docs['ai_rag_parent_ids']), 1)
        msgs = [
            {'role': 'user', 'content': 'q'},
            {'role': 'assistant', 'content': 'a'},
        ]
        remember_rag_entry_ids(docs, 'story_user_documents', ['u1'],
                               slot='user_rag_entry_ids')
        stamp_user_rag_entry_ids(msgs, docs['user_rag_entry_ids'])
        self.assertEqual(
            msgs[0]['ragEntryIds'],
            ['story_user_documents:u1'],
        )

    def test_edit_user_turn_keeps_old_ids_until_caller_clears(self):
        msgs = [
            {
                'role': 'user',
                'content': 'q1',
                'ragEntryIds': ['story_user_documents:u1'],
            },
            {
                'role': 'assistant',
                'content': 'a1',
                'ragEntryIds': ['story_ai_documents:a1'],
            },
        ]
        out = edit_user_turn(msgs, 1, 'q1-edit')
        self.assertEqual(out[0]['ragEntryIds'], ['story_user_documents:u1'])
        dropped = msgs[len(out):]
        self.assertEqual(
            collect_rag_entry_refs([out[0]] + dropped),
            [
                ('story_user_documents', 'u1'),
                ('story_ai_documents', 'a1'),
            ],
        )

    def test_rebranch_rewrites_fork_refs(self):
        """Fork rewrite: copied messages must reference the fork's collections."""
        msgs = [
            {
                'role': 'user',
                'content': 'q1',
                'ragEntryIds': ['story_user_documents:u1'],
            },
            {
                'role': 'assistant',
                'content': 'a1',
                'ragEntryIds': ['story_ai_documents:a1'],
            },
        ]
        rebranch_rag_entry_refs(msgs, 'story', 'testing')
        self.assertEqual(msgs[0]['ragEntryIds'], ['testing_user_documents:u1'])
        self.assertEqual(msgs[1]['ragEntryIds'], ['testing_ai_documents:a1'])

    def test_rebranch_leaves_foreign_refs_alone(self):
        msgs = [
            {
                'role': 'user',
                'ragEntryIds': [
                    'story_user_documents:u1',
                    'assistant_user_documents:x1',
                    'gold_documents:g1',
                ],
            },
            {'role': 'assistant', 'content': 'no refs'},
            'not-a-dict',
        ]
        rebranch_rag_entry_refs(msgs, 'story', 'testing')
        self.assertEqual(
            msgs[0]['ragEntryIds'],
            [
                'testing_user_documents:u1',
                'assistant_user_documents:x1',
                'gold_documents:g1',
            ],
        )
        self.assertNotIn('ragEntryIds', msgs[1])

    def test_rebranch_noop_and_prefix_boundary(self):
        msgs = [{'role': 'user', 'ragEntryIds': ['story_user_documents:u1']}]
        rebranch_rag_entry_refs(msgs, 'story', 'story')
        rebranch_rag_entry_refs(msgs, '', 'testing')
        rebranch_rag_entry_refs(msgs, 'story', '')
        self.assertEqual(msgs[0]['ragEntryIds'], ['story_user_documents:u1'])
        rebranch_rag_entry_refs([], 'story', 'testing')
        rebranch_rag_entry_refs(None, 'story', 'testing')
        # 'test' must not match refs of a branch named 'testing'
        other = [{'role': 'user', 'ragEntryIds': ['testing_user_documents:u1']}]
        rebranch_rag_entry_refs(other, 'test', 'forked')
        self.assertEqual(other[0]['ragEntryIds'], ['testing_user_documents:u1'])
        rebranch_rag_entry_refs(other, 'testing', 'forked')
        self.assertEqual(other[0]['ragEntryIds'], ['forked_user_documents:u1'])

    def test_edit_rerun_on_fork_purges_fork_not_source(self):
        """The re-run bug: purges on a fork must target the fork's collections."""
        seen = []

        class FakeRag:
            def purge_entry_refs(self, refs):
                seen.append(list(refs))
                return len(refs)

        msgs = [
            {
                'role': 'user',
                'content': 'q1',
                'ragEntryIds': ['story_user_documents:u1'],
            },
            {
                'role': 'assistant',
                'content': 'a1',
                'ragEntryIds': ['story_ai_documents:a1'],
            },
            {
                'role': 'user',
                'content': 'q2',
                'ragEntryIds': ['story_user_documents:u2'],
            },
            {
                'role': 'assistant',
                'content': 'a2',
                'ragEntryIds': ['story_ai_documents:a2'],
            },
        ]
        rebranch_rag_entry_refs(msgs, 'story', 'testing')
        sliced = edit_user_turn(msgs, 1, 'q1-edit')  # re-run turn 1, drop rest
        dropped = msgs[len(sliced):]
        stale = [sliced[-1]] if sliced else []
        purge_rag_entries(FakeRag(), stale + dropped)
        self.assertEqual(
            seen,
            [[
                ('testing_user_documents', 'u1'),
                ('testing_ai_documents', 'a1'),
                ('testing_user_documents', 'u2'),
                ('testing_ai_documents', 'a2'),
            ]],
        )


if __name__ == '__main__':
    unittest.main()
