"""Scoring rules in ResumeVerifier._validate_profile, one deduction at a time."""
import pytest

from schemas import ResumeData
from services.resume_verifier import ResumeVerifier

GOOD_EXPERIENCE = {
    "company": "Acme",
    "role": "Engineer",
    "description": "Built the billing pipeline end to end",
}


def resume(**overrides):
    fields = {
        "name": "Ada Lovelace",
        "email": "ada@example.com",
        "phone": "+1 555 0100",
        "linkedin": "linkedin.com/in/ada",
        "summary": "Backend engineer focused on payments, reliability and data pipelines.",
        "experience": [dict(GOOD_EXPERIENCE)],
        "education": [{"institution": "Drexel University"}],
        "skills": ["Python", "Go", "SQL", "Kafka", "AWS"],
    }
    fields.update(overrides)
    return ResumeData(**fields)


def validate(**overrides):
    return ResumeVerifier._validate_profile(resume(**overrides))


def test_complete_profile_scores_100_without_findings():
    result = validate()
    assert result["score"] == 100
    assert result["errors"] == []
    assert result["warnings"] == []


@pytest.mark.parametrize(
    ("overrides", "deduction", "message", "kind"),
    [
        ({"name": "A"}, 20, "Name is required", "errors"),
        ({"email": "ada.example.com"}, 20, "Valid email is required", "errors"),
        ({"phone": None}, 5, "Phone number recommended", "warnings"),
        ({"linkedin": None}, 5, "LinkedIn profile recommended", "warnings"),
        ({"summary": ""}, 15, "Professional summary is required", "errors"),
        ({"summary": "Engineer."}, 10, "Summary is too brief (< 50 chars)", "warnings"),
        ({"summary": "x" * 601}, 5, "Summary is too long (> 600 chars)", "warnings"),
        ({"experience": []}, 25, "At least one work experience is required", "errors"),
        ({"experience": [{**GOOD_EXPERIENCE, "company": ""}]}, 3, "Experience 1: Missing company name", "warnings"),
        ({"experience": [{**GOOD_EXPERIENCE, "role": None}]}, 3, "Experience 1: Missing role/title", "warnings"),
        ({"experience": [{**GOOD_EXPERIENCE, "description": "Did work"}]}, 5, "Experience 1: Description too brief", "warnings"),
        ({"education": []}, 10, "Education information recommended", "warnings"),
        ({"skills": ["Python", "Go"]}, 10, "At least 3 skills recommended", "warnings"),
        ({"skills": ["Python", "Go", "SQL", "AWS"]}, 5, "5+ skills recommended for better ATS compatibility", "warnings"),
    ],
)
def test_each_rule_deducts_its_points(overrides, deduction, message, kind):
    result = validate(**overrides)
    assert result["score"] == 100 - deduction
    assert result[kind] == [message]


def test_summary_length_boundaries():
    assert validate(summary="x" * 50)["warnings"] == []
    assert validate(summary="x" * 600)["warnings"] == []


def test_each_weak_experience_entry_is_reported_by_position():
    result = validate(experience=[dict(GOOD_EXPERIENCE), {"company": "Beta"}])
    assert result["warnings"] == [
        "Experience 2: Missing role/title",
        "Experience 2: Description too brief",
    ]
    assert result["score"] == 100 - 3 - 5


def test_score_never_goes_below_zero():
    result = validate(
        name="",
        email="",
        phone=None,
        linkedin=None,
        summary="",
        experience=[],
        education=[],
        skills=[],
    )
    # 20 + 20 + 5 + 5 + 15 + 25 + 10 + 10 = 110 points of deductions
    assert result["score"] == 0
    assert len(result["errors"]) == 4
