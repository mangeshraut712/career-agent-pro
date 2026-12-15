import pytest

from services.job_service import JobService


@pytest.mark.parametrize(
    "salary",
    [
        "$120k–$150k per year",
        "$120k–$150k\u00a0USD\u202fper\u00a0year",
        "$120.5K - $150K annually",
        "$24.50–$31.75",
        "$120,000 - $150,000 per year",
        "$120,000 - $150,000USD",
        "$24.50–$31.75USD",
    ],
)
def test_local_parser_preserves_salary_range_amounts(salary):
    parsed = JobService(None)._parse_content_locally(
        f"Job Title: Engineer\nSalary: {salary}\nBenefits: Health insurance\n",
        "https://boards.greenhouse.io/acme/jobs/1",
    )

    assert parsed.salary_range == salary


def test_local_parser_does_not_return_truncated_salary_amount():
    parsed = JobService(None)._parse_content_locally(
        "Job Title: Engineer\nSalary: $120,000 - $150,000unknown",
        "https://boards.greenhouse.io/acme/jobs/1",
    )

    assert parsed.salary_range is None
