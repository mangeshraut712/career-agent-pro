"""Exercise the public upload routes without an AI client or real résumé."""
import json
from io import BytesIO
from unittest.mock import AsyncMock, Mock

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
    return upload_file(endpoint, ("resume.txt", text.encode(), "text/plain"))


def upload_file(endpoint, file):
    response = client.post(endpoint, files={"file": file})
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


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_failed_completion_uses_offline_sections(monkeypatch, endpoint):
    # Exercise the real wrappers, which convert failures into JSON error objects.
    provider = Mock()
    create = AsyncMock(side_effect=TimeoutError("fixture provider offline"))
    provider.chat.completions.create = create
    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.client", provider)
    data = upload(endpoint, RESUME)
    create.assert_awaited_once()
    assert "error" not in data
    assert data["email"] == "alex@example.com"
    assert data["skills"] == ["Go", "C", "हिन्दी", "日本語", "Docker"]
    assert [p["name"] for p in data["projects"]] == ["May 2024 Election Map", "Transit Map"]


async def interrupted_stream():
    delta = Mock(content='{"skills":["unconfirmed')
    yield Mock(choices=[Mock(delta=delta)])
    raise TimeoutError("fixture stream interrupted")


def test_interrupted_stream_discards_partial_data_and_completes_locally(monkeypatch):
    provider = Mock()
    provider.chat.completions.create = AsyncMock(return_value=interrupted_stream())
    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.client", provider)
    data = upload("/parse-resume-stream", RESUME)
    assert data["skills"] == ["Go", "C", "हिन्दी", "日本語", "Docker"]
    assert data["projects"][1]["name"] == "Transit Map"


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


def test_section_boundaries_distinguish_inline_labels_from_headings(monkeypatch):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", """Alex Example
Skills: Go, Tools: Docker | Git
Cloud: AWS
Rust, JS
Languages
English, Spanish
Projects
Portfolio: Transit Map (Go)
• Summary: Added route planning
Dashboard (R)
Relevant Experience
Employer (Boston) 2025
""")
    assert data["skills"] == ["Go", "Docker", "Git", "AWS", "Rust", "JS"]
    assert [p["name"] for p in data["projects"]] == ["Portfolio: Transit Map", "Dashboard"]
    assert data["projects"][0]["description"] == "Summary: Added route planning"


@pytest.mark.parametrize("contact", ["https://example.com/profile", "www.example.com", "Boston, MA", "Location: Pune"])
def test_contact_footer_is_not_a_skill(monkeypatch, contact):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    assert upload("/parse-resume", f"Skills: Go\n{contact}")["skills"] == ["Go"]


def test_inline_skill_category_does_not_end_section(monkeypatch):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", "Skills\nTools: Docker\nLeadership: Mentoring\nProgramming: Go")
    assert data["skills"] == ["Docker", "Mentoring", "Go"]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_inline_education_and_employment_do_not_become_skills_or_projects(monkeypatch, endpoint):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload(endpoint, """Alex Example
Skills: Go, C
Languages: Python, R
Leadership: Mentoring
Education: Example University (MS)
Coursework: Economics
Projects: Portfolio: Transit Map (Go)
• Experience: Built a route picker
Work Experience: Example Agency (Boston) 2025
Analyst (Remote) 2024
""")
    assert data["skills"] == ["Go", "C", "Python", "R", "Mentoring"]
    assert [p["name"] for p in data["projects"]] == ["Portfolio: Transit Map"]
    assert data["projects"][0]["description"] == "Experience: Built a route picker"


def test_declared_tool_after_a_date_is_distinct_from_a_subtitle(monkeypatch):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", """Alex Example
Skills: QGIS
Projects
Route Map Jan 2022 - May 2024 | QGIS
• Mapped routes
Census Jan 2022 - May 2024 | Regional Trends
Remote
• Compared regions
""")
    assert [(p["name"], p["description"]) for p in data["projects"]] == [
        ("Route Map", "Mapped routes"),
        ("Census Jan 2022 - May 2024 | Regional Trends", "Compared regions"),
    ]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
@pytest.mark.parametrize("mixed", [False, True])
def test_docx_table_labels_start_and_end_sections(monkeypatch, endpoint, mixed):
    from docx import Document

    monkeypatch.setattr("main.ai_service.is_configured", False)
    doc = Document()
    doc.add_paragraph("Alex Example")
    for label, content in [
        ("Skills", "Languages: Python | Go"),
        ("Education", "Example University (MS)"),
        ("Projects", "Route Planner (Go) 2025"),
        ("Experience", "Example Company (Remote) 2024"),
    ]:
        if mixed and label in {"Skills", "Projects"}:
            doc.add_paragraph(label)
            doc.add_paragraph(content)
        else:
            cells = doc.add_table(rows=1, cols=2).rows[0].cells
            cells[0].text = label
            cells[1].text = content
    output = BytesIO()
    doc.save(output)
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    data = upload_file(endpoint, ("resume.docx", output.getvalue(), mime))
    assert data["skills"] == ["Python", "Go"]
    assert [item["name"] for item in data["projects"]] == ["Route Planner"]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_dated_description_keeps_following_bullet(monkeypatch, endpoint):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    note = "The model used Jan 2020 to Feb 2021 data for training"
    title = "Census Jan 2020 - Feb 2021 regional trends"
    data = upload(endpoint, f"Alex Example\nProjects\nForecast (R)\n{note}\n• Tested predictions\n{title}\n• Mapped trends")
    assert [(p["name"], p["description"]) for p in data["projects"]] == [
        ("Forecast", f"{note} | Tested predictions"),
        (title, "Mapped trends"),
    ]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
@pytest.mark.parametrize("empty", [
    {"name": "", "email": "", "skills": [], "projects": []},
    {"skills": [" "], "projects": [{"name": "", "description": ""}]},
])
def test_empty_provider_template_uses_local_sections(monkeypatch, endpoint, empty):
    payload = json.dumps(empty)

    async def chunks():
        yield Mock(choices=[Mock(delta=Mock(content=payload))])

    response = chunks() if endpoint.endswith("-stream") else Mock(choices=[Mock(message=Mock(content=payload))])
    provider = Mock()
    provider.chat.completions.create = AsyncMock(return_value=response)
    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.client", provider)
    data = upload(endpoint, RESUME)
    provider.chat.completions.create.assert_awaited_once()
    assert data["skills"] == ["Go", "C", "हिन्दी", "日本語", "Docker"]
    assert [project["name"] for project in data["projects"]] == ["May 2024 Election Map", "Transit Map"]
    assert data["email"] == "alex@example.com"


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_one_populated_project_preserves_partial_provider_response(monkeypatch, endpoint):
    payload = json.dumps({"skills": [], "projects": [{"name": "Provider project", "description": ""}]})

    async def completion(*args, **kwargs):
        return payload

    async def stream(*args, **kwargs):
        yield payload

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", completion)
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    data = upload(endpoint, RESUME)
    assert data["skills"] == []
    assert data["projects"] == [{"name": "Provider project", "description": ""}]


@pytest.mark.parametrize("label", ["Summary", "Objective", "Profile"])
def test_inline_narrative_ends_skills(monkeypatch, label):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", f"Alex Example\nSkills: Go\n{label}: Passionate engineer.\nMore prose.")
    assert data["skills"] == ["Go"]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
@pytest.mark.parametrize("payload", [
    {"message": "partial"}, {"skills": "Python"}, {"projects": [42]}, {"projects": [{"technologies": "Go"}]},
    {"name": ["Alex"]}, {"experience": [{"duration": 42}]}, {"skills": ["Go"], "status": "failed"},
])
def test_invalid_provider_shape_recovers_local_projects(monkeypatch, endpoint, payload):
    async def completion(*args, **kwargs):
        return json.dumps(payload)

    async def stream(*args, **kwargs):
        yield json.dumps(payload)

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", completion)
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    data = upload(endpoint, RESUME)
    assert data["skills"] == ["Go", "C", "हिन्दी", "日本語", "Docker"]
    assert data["projects"][1]["name"] == "Transit Map"
    assert not {"message", "status"}.intersection(data)


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
@pytest.mark.parametrize(("contact", "linkedin", "github"), [
    ("LinkedIn: https://www.linkedin.com/in/ada-l/ | GitHub: https://github.com/Ada-L", "ada-l", "Ada-L"),
    ("LinkedIn Profile: linkedin.com/in/ada-l?ref=resume\nGitHub Profile github.com/ada", "ada-l", "ada"),
    ("LinkedIn: ada-l • GitHub: @ada", "ada-l", "ada"),
    ("LinkedIn ada-l | GitHub ada", "ada-l", "ada"),
    ("LinkedIn: learning | GitHub @actions", "learning", "actions"),
    ("GitHub: @ada · LinkedIn: ada-l", "ada-l", "ada"),
    ("LinkedIn: ada-l GitHub: @ada", "ada-l", "ada"),
    ("https://uk.linkedin.com/in/ada-l", "ada-l", ""),
    ("https://in.linkedin.com/in/ada-l/", "ada-l", ""),
    ("https://other.uk.linkedin.com/in/ada-l | https://uk.github.com/ada", "", ""),
    ("GitHub: ada\tPhone: 202-555-0143", "", "ada"),
    ("GitHub: ada Email: alex@example.com", "", "ada"),
    ("LinkedIn: ada-l Phone Number: 202-555-0143", "ada-l", ""),
    ("LinkedIn\tada-l\tGitHub\t@ada", "ada-l", "ada"),
    ("GitHub Profile\tada\tLinkedIn profile\tada-l", "ada-l", "ada"),
    ("GitHub\tActions\tLinkedIn\tLearning", "", ""),
    ("LinkedIn\tProfile\tada-l\tGitHub\tProfile\tada", "ada-l", "ada"),
    ("LinkedIn\tEmail\tGitHub\tPhone", "", ""),
    ("Skills\tGitHub\tPython\tSQL", "", ""),
    ("GitHub\tPython\nGitHub: @ada", "", "ada"),
    ("Ada L\tGitHub\tada\tLondon", "", "ada"),
    ("LinkedIn\tada-l | GitHub\tada, Phone: 12345678", "ada-l", "ada"),
    ("GitHub\tada\nGitHub Developer", "", "ada"),
    ("GitHub:\nada\nLinkedIn:\r\n@ada-l", "ada-l", "ada"),
    ("GitHub:\nEmail: ada@example.org", "", ""),
    ("GitHub: ada\nReferences\nhttps://github.com/mentor", "", "ada"),
    ("LinkedIn: @ada-l | LinkedIn: https://linkedin.com/in/mentor", "ada-l", ""),
    ("https://github.com/ada\nReferences\nGitHub: mentor", "", "ada"),
    ("GitHub\tPython\nhttps://github.com/ada", "", "ada"),
    ("Tools\tGitHub\tDocker", "", ""),
    ("Core Skills:\nGitHub\tPython\tLinkedIn\tExcel", "", ""),
    ("Skills: Java, GitHub\tPython", "", ""),
    ("Technical Skills\nGitHub\tDocker\nLinkedIn: @ada-l", "ada-l", ""),
    ("GitHub\t@ada\nhttps://github.com/mentor", "", "ada"),
    ("(GitHub: ada) | [LinkedIn: ada-l]", "ada-l", "ada"),
    ("Ada Example (GitHub: @ada) [LinkedIn: ada-l]", "ada-l", "ada"),
    ("[GitHub: ada/project] (LinkedIn: https://linkedin.com/company/example)", "", ""),
    ("(GitHub Actions) [LinkedIn Learning]", "", ""),
    ("Profile: Senior Engineer\nGitHub\tada", "", "ada"),
    ("Summary\nLinkedIn\tada-l", "ada-l", ""),
    ("Skills\nGitHub\tPython\nContact\nGitHub\tada", "", "ada"),
    ("GitHub: ada. | LinkedIn: ada-l.", "ada-l", "ada"),
    ("Skills: Python, GitHub Desktop, GitHub CLI", "", ""),
    ("LinkedIn:\u00a0ada-l\u00a0GitHub:\u00a0@ada", "ada-l", "ada"),
    ("LinkedIn: ada-l / GitHub: ada", "ada-l", "ada"),
    ("GitHub: ada - LinkedIn: ada-l", "ada-l", "ada"),
    ("LinkedIn: ada-l — GitHub: @ada", "ada-l", "ada"),
    ("GitHub:\nSkills\nPython, TypeScript", "", ""),
    ("LinkedIn:\r\nExperience\nData Analyst", "", ""),
    ("GitHub:\nProjects\nDemo application", "", ""),
    ("GitHub:\nLinkedIn\tada-l", "ada-l", ""),
    ("LinkedIn:\r\nGitHub\tada", "", "ada"),
    ("GitHub:\nEmail\nada@example.org", "", ""),
    ("LinkedIn:\nExperience\t2021", "", ""),
    ("GitHub:\nSkills | Python", "", ""),
    ("GitHub:\nTools\nDocker", "", ""),
    ("GitHub:\nActions", "", ""),
    ("LinkedIn:\nLearning", "", ""),
    ("LinkedIn:\n@learning", "learning", ""),
    ("GitHub:\nada\tLinkedIn\tada-l", "ada-l", "ada"),
    ("GitHub:\rAda", "", "Ada"),
    ("GitHub:\nLinkedIn | ada-l", "ada-l", ""),
    ("LinkedIn:\nGitHub: | ada", "", "ada"),
    ("GitHub | Actions", "", ""),
    ("GitHub | Python", "", ""),
    ("GitHub | | ada", "", ""),
    ("GitHub | Email", "", ""),
    ("GitHub | ada\nhttps://github.com/mentor", "", "mentor"),
    ("GitHub:\nActions. Phone: 5550123", "", ""),
    ("LinkedIn:\nLearning / Email: ada@example.org", "", ""),
    ("GitHub:\nSkills — Phone: 5550123", "", ""),
    ("LinkedIn:\n@learning. Phone: 5550123", "learning", ""),
    ("GitHub:\nada / Phone: 5550123", "", "ada"),
    ("GitHub:\n@skills", "", "skills"),
    ("LinkedIn: Experience", "Experience", ""),
    ("Profile: Senior Engineer\nGitHub\tada\tLinkedIn\tada-l", "ada-l", "ada"),
    ("Summary\nLinkedIn\tada-l\nGitHub\t@ada", "ada-l", "ada"),
    ("Profile\nSkills\nGitHub\tPython", "", ""),
    ("Experience\nLinkedIn\tPython\nGitHub\tJava", "", ""),
    ("GitHub:\nmobile\nPhone: 12345678", "", "mobile"),
    ("LinkedIn:\r\npersonal\r\nEmail: ada@example.org", "personal", ""),
    ("GitHub:\nPersonal Email: ada@example.org", "", ""),
    ("Profile\nGitHub ada.\nLinkedIn ada-l.", "ada-l", "ada"),
    ("Summary\nLanguages: English\nGitHub\tada", "", "ada"),
    ("Summary\nName:\tGitHub ada\nLinkedIn\tada-l", "ada-l", "ada"),
    ("Profile\nName:\tLinkedIn ada-l\nGitHub\tada", "ada-l", "ada"),
    ("Summary\nName:\tGitHub Actions\nLinkedIn\tDesign", "", ""),
    ("GitHub:\tada\nLinkedIn:\tada-l", "ada-l", "ada"),
    ("Summary\nBuilds pipelines, GitHub Actions\nGitHub\tDesign", "", ""),
    ("Profile\nLinkedIn Learning.\nLinkedIn\tAnalytics", "", ""),
    ("Summary\nGitHub @actions\nLinkedIn\tada", "ada", "actions"),
    ("Summary\nBuilds web apps, GitHub, Docker\nGitHub\tDesign", "", ""),
    ("Profile\nPython; LinkedIn; Data\nLinkedIn\tAnalytics", "", ""),
    ("Summary\n2021 - 2025\nLinkedIn\tDesign", "", ""),
    ("Profile\n----------\nGitHub\tDesign", "", ""),
    ("Summary\n+1 (215) 555-0100\nGitHub\tada", "", "ada"),
    ("GitHub:\nActions.", "", ""),
    ("GitHub:\nSkills.", "", ""),
    ("LinkedIn:\nada-l.", "ada-l", ""),
    ("GitHub | Python.", "", ""),
    ("GitHub | Python, Docker", "", ""),
    ("LinkedIn | Docker; Python", "", ""),
    ("GitHub | ada.", "", "ada"),
    ("Profile\nGitHub ada, LinkedIn ada-l", "ada-l", "ada"),
    ("Summary\nLinkedIn ada-l; GitHub ada", "ada-l", "ada"),
    ("Summary\nGitHub ada • LinkedIn ada-l", "ada-l", "ada"),
    ("Summary\nEmail\nada@example.org\nGitHub\tada", "", "ada"),
    ("Profile\tGitHub\tada\tLinkedIn\tada-l", "ada-l", "ada"),
    ("Summary\nAda Example\tGitHub\tada", "", "ada"),
    ("Objective\nada@example.org\tLinkedIn\tada-l", "ada-l", ""),
    ("Profile\nEmail:\nada@example.org\nGitHub\tada", "", "ada"),
    ("Summary\nLinkedIn\tada-l\nSkills\nLinkedIn Analytics", "ada-l", ""),
    ("Summary\nGitHub ada\nLinkedIn ada-l", "ada-l", "ada"),
    ("Profile\nGitHub Python", "", ""),
    ("Skills\nGitHub Automation", "", ""),
    ("Languages: English\nGitHub\tada", "", "ada"),
    ("https://github.com/ada·https://linkedin.com/in/ada-l", "ada-l", "ada"),
    ("https://linkedin.com/in/ada-l·https://github.com/ada", "ada-l", "ada"),
    ("GitHub ada\nSummary\nGitHub\tDocker", "", "ada"),
    ("LinkedIn ada-l\nObjective\nLinkedIn\tAutomation", "ada-l", ""),
    ("Profile\nGitHub\tPython", "", ""),
    ("Professional Summary\nBuilds web apps\nLinkedIn\tAnalytics", "", ""),
    ("Summary\nGitHub\t@python", "", "python"),
    ("Profile\nGitHub\tada\nLinkedIn\tada-l", "ada-l", "ada"),
    ("Projects\nContact\nLanguages\nLinkedIn\tFrench", "", ""),
    ("Skills\nContact\nAwards\nGitHub\tDeveloper", "", ""),
    ("Experience\nContact\nPublications\nGitHub\tPaper\nContact Details\nGitHub\tada", "", "ada"),
    ("Portfolio: https://example.org\nGitHub\tada", "", "ada"),
    ("Summary\nGitHub\tDesign\nContact\nGitHub\tada", "", "ada"),
    ("GitHub: ada/project", "", ""),
    ("GitHub Enterprise\nGitHub Copilot\nGitHub Pages", "", ""),
    ("https://example.org/github.com/user | https://examplelinkedin.com/in/name", "", ""),
    ("Tools include GitHub Enterprise", "", ""),
    ("GitHub Actions\nhttps://github.com/Ada-L", "", "Ada-L"),
    ("LinkedIn Learning\nSkills: Python, GitHub Actions", "", ""),
    ("LinkedIn: https://linkedin.com/company/example | GitHub: https://example.org", "", ""),
    ("GitHub\nSkills: GitHub Actions\nProjects\nhttps://github.com/other/project", "", ""),
])
def test_local_profile_handles(monkeypatch, endpoint, contact, linkedin, github):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    result = upload(endpoint, "Alex Example\n" + contact)
    assert result["linkedin"] == linkedin
    assert result["github"] == github


@pytest.mark.parametrize("configured", [True, False])
def test_stream_recovery_keeps_same_contact_fields_as_regular_upload(monkeypatch, configured):
    monkeypatch.setattr("main.ai_service.is_configured", configured)
    monkeypatch.setattr("main.ai_service.client", None)
    text = """Alex Example
alex@example.com
+1 202 555 0143
github.com/example
Website: https://example.com
Boston, MA
Skills: Go"""
    regular = upload("/parse-resume", text)
    streamed = upload("/parse-resume-stream", text)
    for field in ("name", "phone", "github", "website", "location", "email", "skills"):
        assert regular[field] and streamed[field] == regular[field]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_supported_project_and_portfolio_aliases_survive_validation(monkeypatch, endpoint):
    payload = {"portfolio": "https://example.com", "projects": ["Map", {"name": "Atlas", "technologies": ["R"]}]}

    async def completion(*args, **kwargs):
        return json.dumps(payload)

    async def stream(*args, **kwargs):
        yield json.dumps(payload)

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", completion)
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    data = upload(endpoint, RESUME)
    assert data["portfolio"] == payload["portfolio"]
    assert data["projects"] == payload["projects"]


@pytest.mark.parametrize("label", ["Summary", "Objective", "Profile"])
def test_inline_project_detail_keeps_following_projects(monkeypatch, label):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    text = f"Alex Example\nProjects\nMap (Go)\n{label}: Regional trends\n• Added routes\nAtlas (R)\n• Forecast"
    data = upload("/parse-resume", text)
    assert [(p["name"], p["description"]) for p in data["projects"]] == [
        ("Map", f"{label}: Regional trends | Added routes"), ("Atlas", "Forecast"),
    ]


def test_inline_profile_project_name_is_preserved(monkeypatch):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", "Alex Example\nProjects\nProfile: Career Map (Go)\n• Added routes")
    assert data["projects"][0]["name"] == "Profile: Career Map"


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_partial_provider_profile_keeps_well_formed_fields(monkeypatch, endpoint):
    payload = {
        "phone": None, "summary": "Cartographer", "skills": ["R", 42, None],
        "experience": [{"company": "Example", "duration": None, "startDate": "2023", "id": "p1"}, None],
        "education": [{"degree": "MS", "graduation_year": 2024}],
        "certifications": [None, "Mapping"], "metadata": {"source": "fixture"},
    }

    async def completion(*args, **kwargs):
        return json.dumps(payload)

    async def stream(*args, **kwargs):
        yield json.dumps(payload)

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", completion)
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    data = upload(endpoint, RESUME)
    assert data["summary"] == "Cartographer"
    assert data["skills"] == ["R"]
    assert data["experience"][0]["company"] == "Example"
    assert data["experience"][0]["start_date"] == "2023"
    assert data["education"][0]["graduation_year"] == "2024"
    assert data["certifications"] == ["Mapping"]
    assert "metadata" not in data


@pytest.mark.parametrize("label", ["Summary", "Profile", "Objective"])
def test_trailing_inline_narrative_ends_projects(monkeypatch, label):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    text = f"Alex Example\nProjects\nMap (Go)\n• Added routes\n{label}: Seeking a role\nAnalyst (Boston)\n• Led a team"
    data = upload("/parse-resume", text)
    assert [(p["name"], p["description"]) for p in data["projects"]] == [("Map", "Added routes")]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
@pytest.mark.parametrize("invalid", [{"skills": "Python"}, {"projects": [42]}, {"skills": [None]}])
def test_invalid_section_recovers_local_data_without_losing_valid_fields(monkeypatch, endpoint, invalid):
    payload = json.dumps({"name": "Alex", "summary": "Mapping", **invalid})

    async def completion(*args, **kwargs):
        return payload

    async def stream(*args, **kwargs):
        yield payload

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", completion)
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    data = upload(endpoint, RESUME)
    assert data["name"] == "Alex"
    assert data["summary"] == "Mapping"
    assert data["skills"] == ["Go", "C", "हिन्दी", "日本語", "Docker"]
    assert [p["name"] for p in data["projects"]] == ["May 2024 Election Map", "Transit Map"]


def test_project_note_before_next_heading_preserves_both_projects(monkeypatch):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    text = "Alex Example\nProjects\nMap (Go)\nSummary: Route planning\nAtlas (R)\n• Forecast"
    data = upload("/parse-resume", text)
    assert [(p["name"], p["description"]) for p in data["projects"]] == [
        ("Map", "Summary: Route planning"), ("Atlas", "Forecast"),
    ]


@pytest.mark.parametrize("next_section", ["Experience", "Education: Example School", "Certifications", ""])
def test_summary_after_title_without_bullets_is_not_a_project_note(monkeypatch, next_section):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    text = f"Alex Example\nProjects\nMap (Go)\nSummary: Seeking a role\n{next_section}"
    data = upload("/parse-resume", text)
    assert [(p["name"], p["description"]) for p in data["projects"]] == [("Map", "")]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_recover_malformed_history_from_labeled_sections(monkeypatch, endpoint):
    payload = json.dumps({
        "summary": "Mapping", "skills": ["R"], "experience": "wrong type",
        "education": {"degree": "bad"}, "certifications": [None],
    })

    async def completion(*args, **kwargs):
        return payload

    async def stream(*args, **kwargs):
        yield payload

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", completion)
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    data = upload(endpoint, """Alex Example
Skills: Go
Experience
Example Labs
Engineer Jan 2020 - Present
• Built a route planning dashboard
Education
Example University
Master of Science in Geography 2019
Certifications
• GIS Certificate
References
Available on request""")
    assert data["summary"] == "Mapping"
    assert data["skills"] == ["R"]
    assert data["experience"][0]["role"] == "Engineer"
    assert data["education"][0]["institution"] == "Example University"
    assert data["certifications"] == ["GIS Certificate"]


@pytest.mark.parametrize("middle", ["Remote", "2024", "Boston, MA", "Stack: Go", "Built a map"])
def test_project_detail_after_metadata_keeps_subsequent_projects(monkeypatch, middle):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    text = f"Alex Example\nProjects\nMap (Go)\n{middle}\nSummary: Route planning\n• Added routes\nAtlas (R)"
    data = upload("/parse-resume", text)
    assert [p["name"] for p in data["projects"]] == ["Map", "Atlas"]
    assert data["projects"][0]["description"].endswith("Summary: Route planning | Added routes")


@pytest.mark.parametrize("tail", ["", "\nRemote", "\n2024", "\nBuilt a map\nAtlas (R)"])
def test_labelled_project_title_needs_no_bullet(monkeypatch, tail):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload("/parse-resume", f"Alex Example\nProjects\nProfile: Career Map (Go){tail}")
    assert data["projects"][0]["name"] == "Profile: Career Map"


@pytest.mark.parametrize("heading,expected", [
    ("Managed Services Portal", "Managed Services Portal"),
    ("Profile: Career Map (Go)", "Profile: Career Map"),
    ("Data Pipeline, ML", "Data Pipeline, ML"),
])
def test_project_note_before_another_title_preserves_the_next_list(monkeypatch, heading, expected):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    text = f"Alex Example\nProjects\nFirst (R)\nSummary: Regional data\n{heading}\n• Second result"
    projects = upload("/parse-resume", text)["projects"]
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", "Summary: Regional data"), (expected, "Second result"),
    ]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_compound_skill_labels_and_spaced_tools_in_projects(monkeypatch, endpoint):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    data = upload(endpoint, """Alex Example
Technical Skills:
Programming Languages, Frameworks: Python, React
Go, Cloud Platforms, Developer Tools: Map    Studio | Go
Projects
Atlas (R)
Used Map    Studio
• Published results
""")
    assert data["skills"] == ["Python", "React", "Go", "Map Studio"]
    assert [(p["name"], p["description"]) for p in data["projects"]] == [
        ("Atlas", "Used Map    Studio | Published results"),
    ]


@pytest.mark.parametrize("endpoint", ["/parse-resume", "/parse-resume-stream"])
def test_nested_labels_and_dated_descriptions_survive_upload(monkeypatch, endpoint):
    monkeypatch.setattr("main.ai_service.is_configured", False)
    text = """Alex Example
Skills: Development: .NET Frameworks, Libraries: C#, Go
Projects
First (Go)
Analyzed Jan 2020 to Feb 2021
• Validated the results
Built Dashboard Jan 2022 - Feb 2023
• Shared metrics"""
    data = upload(endpoint, text)
    assert data["skills"] == ["C#", "Go"]
    assert [(p["name"], p["description"]) for p in data["projects"]] == [
        ("First", "Analyzed Jan 2020 to Feb 2021 | Validated the results"),
        ("Built Dashboard", "Shared metrics"),
    ]


@pytest.mark.parametrize("invalid", [{}, {"name": None, "phone": 42, "email": " ", "location": []}])
def test_partial_stream_keeps_local_contacts_and_valid_provider_fields(monkeypatch, invalid):
    text = """Contact Information
Name: Alex Example
alex@example.com
+1 202 555 0143
github.com/example
Website: https://example.com
Boston, MA
Skills: Go"""
    payload = json.dumps({"summary": "Cartographer", "github": "chosen", "skills": [], **invalid})

    async def stream(*args, **kwargs):
        yield payload

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", AsyncMock(return_value=payload))
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    regular = upload("/parse-resume", text)
    streamed = upload("/parse-resume-stream", text)
    assert streamed["name"] == "Alex Example"
    assert streamed["summary"] == "Cartographer"
    assert streamed["github"] == "chosen"
    assert streamed["skills"] == []
    for field in ("name", "email", "phone", "website", "location"):
        assert regular[field] and streamed.get(field) == regular[field]


@pytest.mark.parametrize("first", [
    "Projects", "Technical Skills: Go", "Education", "Website: https://example.com", "Employment History",
    "Email Address: alex@example.com", "Cell Phone: +1 202 555 0143", "LinkedIn Profile: linkedin.com/in/example",
])
def test_partial_response_does_not_use_a_section_or_link_as_name(monkeypatch, first):
    payload = '{"summary":"Cartographer"}'

    async def stream(*args, **kwargs):
        yield payload

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", AsyncMock(return_value=payload))
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    for endpoint in ("/parse-resume-stream", "/parse-resume"):
        data = upload(endpoint, f"{first}\nProjects\nAtlas (Go)\n- Added routes")
        assert not data.get("name")
        assert data["summary"] == "Cartographer"


@pytest.mark.parametrize("header", [
    "Email Address: alex@example.com\nAlex Example",
    "Phone Number: +1 202 555 0143 | Alex Example",
    "LinkedIn Profile: https://linkedin.com/in/example\nAlex Example",
    "Cell: +1 202 555 0143\nAlex Example",
    "Contact Number | +1 202 555 0143 | Alex Example",
    "Work E-mail Address alex@example.com\nAlex Example",
    "GitHub Profile github.com/example\nAlex Example",
    "Alex Example   Phone Number: +1 202 555 0143",
    "Alex Example Email Address: alex@example.com",
    "Alex Example | github.com/example",
    "Alex Example https://example.com",
    "Alex Example • LinkedIn: linkedin.com/in/example",
    "Alex Example: Software Engineer",
    "Name: Alex Example | alex@example.com",
    "Full Name: Alex Example   GitHub: example",
    "Portfolio: https://example.com\nAlex Example",
    "Languages: English, Marathi\nAlex Example",
    "Website: https://example.com | Alex Example",
    "GitHub | https://github.com/example\nAlex Example",
    "Mobile: +1 202 555 0143\nAlex Example",
    "Portfolio | https://example.com\nAlex Example",
    "alex@example.com | Alex Example | +1 202 555 0143",
])
def test_partial_profile_reads_name_from_contact_header(monkeypatch, header):
    payload = '{"summary":"Cartographer"}'

    async def stream(*args, **kwargs):
        yield payload

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", AsyncMock(return_value=payload))
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    for endpoint in ("/parse-resume-stream", "/parse-resume"):
        data = upload(endpoint, f"{header}\nSoftware Engineer\nSkills: Go")
        assert data["name"] == "Alex Example"


@pytest.mark.parametrize("headline", [
    {"title": "Cartographer"}, {"jobTitle": "Cartographer"},
    {"title": "Older headline", "jobTitle": "Cartographer"},
])
def test_partial_profile_has_same_job_title_on_both_routes(monkeypatch, headline):
    payload = json.dumps({**headline, "name": "Chosen Name"})

    async def stream(*args, **kwargs):
        yield payload

    monkeypatch.setattr("main.ai_service.is_configured", True)
    monkeypatch.setattr("main.ai_service.get_completion", AsyncMock(return_value=payload))
    monkeypatch.setattr("main.ai_service.stream_completion", stream)
    for endpoint in ("/parse-resume-stream", "/parse-resume"):
        data = upload(endpoint, RESUME)
        assert data["name"] == "Chosen Name"
        assert data["jobTitle"] == "Cartographer"
        assert "title" not in data
