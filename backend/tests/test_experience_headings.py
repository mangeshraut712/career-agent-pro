"""Check the text in exported documents, including incomplete experience rows."""

import pytest

from schemas import ResumeData, ResumeExportData
from services.export_service import ExportService
from services.resume_parser import ResumeParser


@pytest.mark.parametrize("model", [ResumeData, ResumeExportData])
@pytest.mark.parametrize("extension", ["docx", "pdf"])
def test_partial_experience_headings_use_only_supplied_details(tmp_path, model, extension):
    resume = model(
        name="Example Candidate",
        email="person@example.org",
        summary="Experience designing prototypes.",
        skills=[],
        education=[],
        experience=[
            {"role": "Engineer", "company": "Example Labs"},
            {"role": "Freelancer"},
            {"company": "Example Studio", "role": "  "},
            {"duration": "2021-2023", "description": "Built prototypes"},
        ],
    )
    path = tmp_path / f"resume.{extension}"
    if extension == "docx":
        ExportService.to_docx(resume, str(path))
    else:
        ExportService.to_pdf(resume, str(path))

    text = ResumeParser.extract_text(path.read_bytes(), path.name)
    lines = [line.strip() for line in text.splitlines()]
    assert "Experience" in lines, f"Missing Experience heading in {extension} export"
    experience = " ".join(lines[lines.index("Experience") + 1:])
    assert " ".join(experience.split()) == (
        "Engineer at Example Labs Freelancer Example Studio 2021-2023 Built prototypes"
    )
