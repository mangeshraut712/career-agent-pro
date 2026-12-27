import pytest
from services.jd_assessor import JDAssessor, FitLevel, term_in_text


def test_term_in_text_matching():
    assert term_in_text("We need an experienced python engineer", "python") is True
    assert term_in_text("Collaborate with multiple engineering teams daily", "team") is True
    assert term_in_text("Must write javascript code", "java") is False
    assert term_in_text("Strong relationship building skills", "ship") is False
    assert term_in_text("", "python") is False
    assert term_in_text(None, "python") is False
    assert term_in_text("Python", None) is False


def test_analyze_skills_intelligence():
    jd = (
        "We are looking for a software architect with strong python, sql, and react skills. "
        "Experience with gcp cloud and generative ai llms is a big plus."
    )
    intel = JDAssessor.analyze_skills_intelligence(jd)
    assert "python" in intel["prioritized_tier_1"]
    assert "sql" in intel["prioritized_tier_1"]
    assert "react" in intel["prioritized_tier_1"]
    assert intel["tier_2_swaps"].get("aws") == "gcp"
    assert "ai_heavy" in intel["detected_domains"]
    assert isinstance(intel["recommendations"], list)


def test_analyze_skills_intelligence_empty_input():
    intel = JDAssessor.analyze_skills_intelligence("")
    assert intel["prioritized_tier_1"] == []
    assert intel["detected_domains"] == []

    intel_none = JDAssessor.analyze_skills_intelligence(None)
    assert intel_none["prioritized_tier_1"] == []


def test_jd_assessor_assess_strong_fit():
    jd = (
        "Remote Senior Python developer to lead cloud architecture on AWS with SQL databases. "
        "High growth team with 0-to-1 product ownership."
    )
    resume = {
        "skills": ["python", "aws", "sql", "api", "database", "lead", "product", "growth"],
        "experience": [
            {
                "role": "Lead Engineer",
                "company": "Tech Corp",
                "description": "Led team building scalable cloud APIs with python and managed SQL databases on AWS. Drove 0-to-1 product delivery and user growth."
            }
        ]
    }
    assessment = JDAssessor.assess(jd, resume)
    assert assessment.fit_score >= 85
    assert assessment.fit_level in (FitLevel.STRONG, FitLevel.EXCELLENT)
    assert len(assessment.strengths) > 0
    assert assessment.interest_level >= 8
    assert assessment.decision == "PROCEED (High Priority)"


def test_jd_assessor_assess_empty_profile():
    jd = "Software engineer"
    assessment = JDAssessor.assess(jd, {})
    assert assessment.fit_score >= 0
    assert isinstance(assessment.action_items, list)
    assert isinstance(assessment.gaps, list)

    assessment_none = JDAssessor.assess(None, None)
    assert assessment_none.fit_score == 0


@pytest.mark.parametrize(
    "text, term",
    [
        # Whole-term matching must not be narrower than the substring search it
        # replaced: a posting that says "mentoring" is asking for mentoring.
        ("You'll be mentoring junior engineers", "mentor"),
        ("mentored new hires", "mentor"),
        ("coaching new hires", "coach"),
        ("coached the team", "coach"),
        ("coaches across the org", "coach"),
        ("leading a team", "lead"),
        ("managed a budget", "manage"),
        ("managing stakeholders", "manage"),
        ("Join our bootstrapped software company", "bootstrap"),
        ("bootstrapping the team", "bootstrap"),
        ("shipping weekly", "ship"),
        ("shipped the feature", "ship"),
        ("launched the product", "launch"),
        ("planning the roadmap", "plan"),
        ("stopped the rollout", "stop"),
        ("overseeing delivery", "oversee"),
        ("agreeing on scope", "agree"),
        # y becomes i before -ed.
        ("studied the market", "study"),
        ("carried the project", "carry"),
        ("applied the framework", "apply"),
    ],
)
def test_term_in_text_matches_regular_inflections(text, term):
    assert term_in_text(text, term) is True


@pytest.mark.parametrize("text, term", [("e", "e"), ("a e", "e"), ("x", "x"), ("ab", "b"), ("", "e")])
def test_term_in_text_handles_single_character_terms(text, term):
    # A one-character term has no preceding character to inspect for the e-drop
    # and doubling rules; this used to raise IndexError.
    assert isinstance(term_in_text(text, term), bool)
    assert term_in_text(text, term) is (len(text.split()) > 0 and term in text.split())


@pytest.mark.parametrize("text, term", [("ing is a word", "e"), ("he led", "e"), ("ers", "e"), ("eds", "e"), ("sing", "s")])
def test_single_character_term_does_not_match_bare_suffixes(text, term):
    # Stripping a one-character term leaves only a suffix such as "ed" or
    # "ers", which would otherwise match as a word of its own.
    assert term_in_text(text, term) is False


@pytest.mark.parametrize(
    "text, term",
    [
        # ...but a shared stem is still not a match.
        ("Must write javascript code", "java"),
        ("Strong relationship building skills", "ship"),
        ("a misleading title", "lead"),
        ("employee management", "manage"),
        ("seeding the database", "see"),
        ("regrown from cuttings", "grow"),
        ("10-15 years of experience", "0-1"),
        # The y-to-i rule replaces, not adds: the naive spelling is not generated.
        ("studyed the market", "study"),
        ("carryed the project", "carry"),
    ],
)
def test_term_in_text_still_rejects_shared_stems(text, term):
    assert term_in_text(text, term) is False


@pytest.mark.parametrize(
    "job, skills, score, strengths, gaps",
    [
        ("Barista", [], 0, [], []),
        ("Python", [], 0, [], ["Technical Skills"]),
        ("Python", ["Python"], 100, ["Technical Skills"], []),
        ("Mentor", ["Mentor"], 100, ["Leadership"], []),
    ],
)
def test_fit_advice_uses_only_scored_competencies(job, skills, score, strengths, gaps):
    from services.jd_assessor import assess_job_fit

    result = assess_job_fit(job, {"skills": skills})
    assert result["fit_score"] == score
    assert result["gaps"] == gaps
    assert result["strengths"] == strengths
    lead = [item for item in result["action_items"] if "Lead with" in item]
    if strengths:
        assert len(lead) == 1
        assert f"Lead with {strengths[0].lower()} experience" in lead[0]
    else:
        assert not lead


def test_zero_weight_keywords_do_not_create_gaps_or_advice():
    result = JDAssessor.assess(
        "Python and SQL",
        {"skills": ["SQL"]},
        custom_competencies={
            "optional": {"keywords": ["python"], "weight": 0},
            "required": {"keywords": ["sql"], "weight": 1},
        },
    )
    assert result.fit_score == 100
    assert result.strengths == ["Required"]
    assert not result.gaps
    assert all("optional" not in item.lower() for item in result.action_items)
