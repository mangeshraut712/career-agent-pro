"""Exercise the public upload routes without an AI client or real résumé."""
import json

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)
RESUME = """Alex Example
alex@example.com
Technical Skills:
Languages: Go, C, हिन्दी, 日本語, 2020
Tools: Docker | Go
Selected Projects
May 2024 Election Map (Python) Jan 2025 — Present
• Rendered county results
Transit Map Feb 2025 - Now | Go
• Built a route picker
Education
Example University (MS) 2025
"""


def upload(endpoint, text):
    response = client.post(endpoint, files={"file": ("resume.txt", text.encode(), "text/plain")})
    assert response.status_code == 200
    if endpoint.endswith("-stream"):
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert events[-1]["status"] == "completed"
        return events[-1]["data"]
    return response.json()


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_offline_upload_preserves_project_titles_and_skills(monkeypatch, endpoint):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload(endpoint, RESUME.replace("\n", "\r\n"))
    assert [p["name"] for p in data["projects"]] == ["May 2024 Election Map", "Transit Map"]
    assert data["projects"][0]["description"] == "Rendered county results"
    assert data["projects"][1]["description"] == "Built a route picker"
    assert data["skills"] == ["Go", "C", "हिन्दी", "日本語", "Docker"]


def test_offline_inline_skills_stop_before_work_history(monkeypatch):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", "Alex Example\nSkills: Go, C++, @angular/core\nWork Experience\nExample (Inc) 2024")
    assert data["skills"] == ["Go", "C++", "@angular/core"]
    assert data["projects"] == []


def test_prose_is_not_a_section_heading(monkeypatch):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", "Alex Example\nI managed projects\nExample (Inc) 2024\nMentored skills\nFinance")
    assert data["projects"] == data["skills"] == []


def test_configured_parser_preserves_model_output(monkeypatch):
    async def completion(*args, **kwargs):
        return '{"skills":["Python"],"projects":[{"name":"Election Map"}]}'

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", completion)
    data = upload("/parse-resume", RESUME)
    assert data["skills"] == ["Python"]
    assert data["projects"] == [{"name": "Election Map"}]


def test_failed_completion_uses_offline_sections(monkeypatch):
    async def unavailable(*args, **kwargs):
        raise RuntimeError("fixture provider offline")

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", unavailable)
    data = upload("/parse-resume", RESUME)
    assert data["skills"] == ["Go", "C", "हिन्दी", "日本語", "Docker"]
    assert [p["name"] for p in data["projects"]] == ["May 2024 Election Map", "Transit Map"]


def test_configured_stream_preserves_model_output(monkeypatch):
    async def completion(*args, **kwargs):
        yield '{"skills":["Python"],"projects":[{"name":"Election Map"}]}'

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.stream_completion", completion)
    data = upload("/parse-resume-stream", RESUME)
    assert data["skills"] == ["Python"]
    assert data["projects"] == [{"name": "Election Map"}]


@pytest.mark.parametrize("contact", ["Contact Information\nalex@example.com", "alex@example.com", "Email: alex@example.com"])
def test_following_contact_details_do_not_leak_into_skills(monkeypatch, contact):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", f"Skills\nPython\n{contact}\nEducation\nExample College")
    assert data["skills"] == ["Python"]
