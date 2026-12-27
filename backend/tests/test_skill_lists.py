"""Offline upload should retain individual skills without importing notes."""
import json

import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.mark.parametrize("route", ["/parse-resume", "/parse-resume-stream"])
@pytest.mark.parametrize("line, expected", [
    ("Languages: Go; C++; Tools: Docker; Git; Go", ["Go", "C++", "Docker", "Git"]),
    ("Python; TypeScript; JavaScript; PostgreSQL; Kubernetes",
     ["Python", "TypeScript", "JavaScript", "PostgreSQL", "Kubernetes"]),
    ("Python (coursework;\nacademic only); Go", ["Python", "Go"]),
    ("C++（projects；\nSQL (training,\n2020)）；Git", ["C++", "Git"]),
    ("Tools (classroom;\npractice): Git; Docker", ["Git", "Docker"]),
    ("C++; Languages（course；\ntraining） ： Go; R", ["C++", "Go", "R"]),
    ("Go (coursework;\nacademic only) Tools: Git", ["Go", "Git"]),
    ("C++（projects；\nSQL (training)） Languages： R", ["C++", "R"]),
    ("Python (coursework; 2 years, academic only); R", ["Python", "R"]),
    ("Go (SQL (advanced); 3 years); Tools: Git", ["Go", "Git"]),
    ("Tools：Docker（training；2020）；Git", ["Docker", "Git"]),
    ("Python，Go；日本語、C#؛ हिन्दी،Go", ["Python", "Go", "日本語", "C#", "हिन्दी"]),
])
def test_offline_skill_lists(monkeypatch, route, line, expected):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    text = f"Example Candidate\nTechnical Skills: {line}\nEducation\nExample College"
    response = TestClient(app).post(route, files={"file": ("skills.txt", text.encode(), "text/plain")})
    assert response.status_code == 200
    if route.endswith("-stream"):
        events = [json.loads(row[6:]) for row in response.text.splitlines() if row.startswith("data: ")]
        assert events[-1]["status"] == "completed"
        data = events[-1]["data"]
    else:
        data = response.json()
    assert data["skills"] == expected
