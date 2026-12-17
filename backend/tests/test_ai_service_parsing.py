"""Local (no-LLM) parsing helpers in AIService.

The service is built with __new__ so no API client or key is involved; these
helpers only use their arguments.
"""
import pytest

from services.ai_service import AIService

FENCE = "```"


@pytest.fixture
def service():
    return AIService.__new__(AIService)


# --- fences


def test_strip_fences_keeps_the_word_json_inside_the_body(service):
    raw = FENCE + 'json\n{"skills": ["jsonschema", "JSON", "json-ld"]}\n' + FENCE
    assert service._strip_fences(raw) == '{"skills": ["jsonschema", "JSON", "json-ld"]}'


def test_strip_fences_drops_any_language_tag_or_none(service):
    assert service._strip_fences(FENCE + "text\nDear Hiring Manager,\n" + FENCE) == "Dear Hiring Manager,"
    assert service._strip_fences(FENCE + '\n{"a": 1}\n' + FENCE) == '{"a": 1}'
    assert service._strip_fences(FENCE + 'JSON {"a": 1}' + FENCE) == '{"a": 1}'


def test_strip_fences_takes_the_first_block_and_leaves_plain_text(service):
    assert service._strip_fences('Here:\n' + FENCE + 'json\n[1]\n' + FENCE + '\nThanks') == "[1]"
    letter = "I built json APIs for payments."
    assert service._strip_fences(letter) == letter
