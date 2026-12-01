"""Offline resume parsing must read the location as whole words."""

import asyncio

from services.ai_service import AIService


def _offline_service():
    svc = AIService.__new__(AIService)  # skip __init__ so no API client is built
    svc.is_configured = False
    svc.client = None
    return svc


def _location(text):
    return asyncio.run(_offline_service().parse_resume(text))["location"]


def test_location_is_not_taken_from_inside_a_word():
    # "ca" inside "Jessica" used to match the CA state code and captured "ca Sm".
    assert _location("Jessica Smith\njessica@example.com\nPython developer") == ""
    assert _location("Pasadena Education\nSkills: Python") == ""


def test_real_city_with_state_and_zip_is_kept():
    assert _location("Jane Doe\njane@example.com\nBoston, MA 02134\n") == "Boston MA 02134"


def test_following_word_is_not_swallowed_as_a_state():
    assert _location("Jane Doe\njane@example.com\nPune Software Engineer\n") == "Pune"
