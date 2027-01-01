"""Run with: python src/model_orchestrator_test.py

Avoid `python -m src.model_orchestrator_test` — src/__init__.py imports langchain.
"""
# pylint: disable=missing-function-docstring  # test names carry the intent
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from types import SimpleNamespace
from unittest.mock import MagicMock

from model_orchestrator import (  # noqa: C0413
    MAX_AGENT_CALLS,
    STORY_COMPLETION_CAP,
    Orchestration,
)
from chat_utils import ChatOptions, RAGTag  # noqa: C0413


def mode_tag(content: str) -> list[RAGTag]:
    """One assistant_mode tag, the shape the pre-processor parser emits."""
    return [RAGTag('assistant_mode', content)]


class ExtractModeTest(unittest.TestCase):
    """The tagger emits opaque type_N IDs; they must map to role keys."""

    def test_type_ids_map_to_role_keys(self):
        cases = {
            'type_1': 'general',
            'type_2': 'casual',
            'type_4': 'coding',
            'type_5': 'structured',
        }
        for raw, route in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(
                    Orchestration._extract_mode(mode_tag(raw)), route)

    def test_legacy_names_still_route(self):
        """Old prompts / stored tags used the semantic names."""
        for raw in ('general', 'casual', 'coding', 'structured'):
            self.assertEqual(
                Orchestration._extract_mode(mode_tag(raw)), raw)

    def test_missing_tag_defaults_to_general(self):
        self.assertEqual(Orchestration._extract_mode([]), 'general')

    def test_unknown_value_falls_back_to_general(self):
        """A hallucinated route must degrade to the safe default."""
        self.assertEqual(
            Orchestration._extract_mode(mode_tag('poetry')), 'general')

    def test_tagger_vision_without_pixels_forces_structured(self):
        """Vision is never a tagger decision — only attached pixels force it."""
        documents = {}
        self.assertEqual(
            Orchestration._extract_mode(mode_tag('type_3'), documents),
            'structured')
        self.assertEqual(
            Orchestration._extract_mode(mode_tag('vision'), documents),
            'structured')

    def test_tagger_vision_with_pixels_keeps_vision(self):
        documents = {'dynamic_images': ['fake.png']}
        self.assertEqual(
            Orchestration._extract_mode(mode_tag('type_3'), documents),
            'vision')

    def test_case_and_whitespace_are_normalized(self):
        self.assertEqual(
            Orchestration._extract_mode(mode_tag('  Type_5 ')), 'structured')


class AliasTableTest(unittest.TestCase):
    """The alias table must cover the prompt vocabulary exactly."""

    def test_every_tagger_id_is_mapped(self):
        # tagging_human.md §6 allows exactly these IDs.
        self.assertEqual(
            sorted(Orchestration._MODE_ALIASES),
            ['casual', 'coding', 'general', 'structured',
             'type_1', 'type_2', 'type_3', 'type_4', 'type_5', 'vision'],
        )

    def test_every_mapped_id_resolves_to_a_role_key(self):
        roles = {'story', 'polisher', 'vision', 'agent', 'nsfw',
                 'casual', 'coding', 'structured', 'general'}
        for route in Orchestration._MODE_ALIASES.values():
            self.assertIn(route, roles)


class CompletionBudgetTest(unittest.TestCase):
    """story/nsfw clamp the configured budget; every other role keeps it."""

    @staticmethod
    def _args(**overrides) -> ChatOptions:
        kwargs = {'completion_tokens': 8000}
        kwargs.update(overrides)
        return ChatOptions(**kwargs)

    def test_story_clamped_to_default_cap(self):
        self.assertEqual(
            Orchestration.completion_budget(self._args(), 'story'), 2000)

    def test_story_respects_raised_cap(self):
        self.assertEqual(
            Orchestration.completion_budget(
                self._args(story_completion_cap=8000), 'story'), 8000)

    def test_zero_cap_disables_the_clamp(self):
        self.assertEqual(
            Orchestration.completion_budget(
                self._args(story_completion_cap=0), 'story'), 8000)

    def test_nsfw_clamped_too(self):
        self.assertEqual(
            Orchestration.completion_budget(self._args(), 'nsfw'), 2000)

    def test_other_roles_keep_configured_budget(self):
        for role in ('agent', 'vision', 'casual', 'general', 'polisher', ''):
            self.assertEqual(
                Orchestration.completion_budget(self._args(), role), 8000)

    def test_shared_kwargs_carry_the_budget(self):
        raised = Orchestration._shared_llm_kwargs(  # pylint: disable=protected-access
            self._args(story_completion_cap=8000), {}, 'story')
        self.assertEqual(raised['max_completion_tokens'], 8000)
        clamped = Orchestration._shared_llm_kwargs(  # pylint: disable=protected-access
            self._args(), {}, 'story')
        self.assertEqual(clamped['max_completion_tokens'], 2000)

    def test_stub_args_without_the_field_fall_back_to_the_constant(self):
        stub = SimpleNamespace(
            completion_tokens=8000, frequency_penalty=0.0,
            presence_penalty=0.0, api_key='none', seed=None,
        )
        self.assertEqual(
            Orchestration.completion_budget(stub, 'story'),
            STORY_COMPLETION_CAP,
        )


def _orch() -> Orchestration:
    """Bare Orchestration with just the attributes requires_agent touches."""
    orch = Orchestration.__new__(Orchestration)
    orch.args = MagicMock()
    orch.args.assistant_mode = True
    orch.args.distrust_confidence = 0.5
    orch.args.debug = False
    orch.console = MagicMock()
    agent_llm = MagicMock()
    agent_llm.model_name = 'test-agent'
    setattr(orch, '_Orchestration__llm', {'agent': agent_llm})
    return orch


def _confidence_tags(value: float) -> list[RAGTag]:
    return [RAGTag(tag='answer_confidence', content=str(value))]


class UrlGuardTest(unittest.TestCase):
    """A user-supplied URL suppresses the automatic agent triggers."""

    def test_url_blocks_low_confidence_trigger(self):
        orch = _orch()
        documents = {'user_query': 'scrape https://github.com/org/repo/pull/9 please'}
        self.assertFalse(orch.requires_agent(_confidence_tags(0.2), documents))

    def test_url_blocks_live_query_trigger(self):
        orch = _orch()
        documents = {'user_query': 'latest release notes https://docs.dev/changelog'}
        self.assertFalse(orch.requires_agent(_confidence_tags(1.0), documents))

    def test_url_blocks_tagger_search_internet(self):
        """Tagger search_internet sets use_agent alone — not explicit."""
        orch = _orch()
        documents = {
            'user_query': 'what does https://example.com/post say',
            'use_agent': True,
        }
        self.assertFalse(orch.requires_agent(_confidence_tags(0.3), documents))

    def test_url_with_explicit_agent_still_runs(self):
        """\\agent / Spur toggle set use_agent AND in_line_commands."""
        orch = _orch()
        documents = {
            'user_query': 'search https://example.com/post',
            'use_agent': True,
            'in_line_commands': 'Meta: [agent]',
        }
        self.assertTrue(orch.requires_agent(_confidence_tags(0.9), documents))

    def test_url_with_agent_command_list_still_runs(self):
        orch = _orch()
        documents = {
            'user_query': '\\agent summarize https://example.com/post',
            'use_agent': True,
            'in_line_commands': ['agent'],
        }
        self.assertTrue(orch.requires_agent(_confidence_tags(0.9), documents))


class AutoTriggerUnchangedTest(unittest.TestCase):
    """No URL: the pre-existing triggers behave as before."""

    def test_low_confidence_still_triggers(self):
        orch = _orch()
        documents = {'user_query': 'what is the weather in Tampa'}
        self.assertTrue(orch.requires_agent(_confidence_tags(0.2), documents))

    def test_live_query_still_triggers(self):
        orch = _orch()
        documents = {'user_query': 'NVDA share price right now'}
        self.assertTrue(orch.requires_agent(_confidence_tags(1.0), documents))

    def test_tagger_search_internet_still_triggers(self):
        orch = _orch()
        documents = {'user_query': 'who won the game last night', 'use_agent': True}
        self.assertTrue(orch.requires_agent(_confidence_tags(0.9), documents))

    def test_confident_stable_query_stays_off(self):
        orch = _orch()
        documents = {'user_query': 'explain recursion to me'}
        self.assertFalse(orch.requires_agent(_confidence_tags(0.95), documents))

    def test_trivial_query_stays_off(self):
        orch = _orch()
        documents = {'user_query': 'hi'}
        self.assertFalse(orch.requires_agent(_confidence_tags(0.2), documents))

    def test_agent_ran_blocks_rerun(self):
        orch = _orch()
        documents = {'user_query': 'weather today', 'agent_ran': True}
        self.assertFalse(orch.requires_agent(_confidence_tags(0.2), documents))

    def test_agent_call_cap_blocks_rerun(self):
        orch = _orch()
        documents = {'user_query': 'weather today', 'agent_calls': MAX_AGENT_CALLS}
        self.assertFalse(orch.requires_agent(_confidence_tags(0.2), documents))


class FollowupGateTest(unittest.TestCase):
    """The follow-up round keeps its short-circuit regardless of URLs."""

    def test_agent_followup_flag_runs_even_with_url(self):
        orch = _orch()
        documents = {
            'user_query': 'https://example.com/post',
            'agent_followup': True,
        }
        self.assertTrue(orch.requires_agent(_confidence_tags(0.9), documents))

    def test_agent_followup_flag_runs_without_url(self):
        orch = _orch()
        documents = {'user_query': 'who won the game', 'agent_followup': True}
        self.assertTrue(orch.requires_agent(_confidence_tags(0.9), documents))


if __name__ == '__main__':
    unittest.main()
