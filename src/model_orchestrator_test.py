"""Run with: python src/model_orchestrator_test.py

Avoid `python -m src.model_orchestrator_test` — src/__init__.py imports langchain.
"""
# pylint: disable=missing-function-docstring  # test names carry the intent
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_orchestrator import Orchestration  # noqa: C0413
from chat_utils import RAGTag  # noqa: C0413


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


if __name__ == '__main__':
    unittest.main()