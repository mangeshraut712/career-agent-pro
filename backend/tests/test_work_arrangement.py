"""Local job parser: work arrangement must respect negation."""

from services.job_service import JobService


def _parse(content: str):
    return JobService(None)._parse_content_locally(
        content,
        "https://boards.greenhouse.io/acme/jobs/1",
    )


def test_not_remote_on_site_posting_is_on_site():
    """'not remote' was matched as Remote and appended to the location.

    An on-site posting that says the role is not remote came back as
    work_arrangement Remote and location 'Austin, TX (Remote)'.
    """
    job = _parse(
        "Job Title: Accountant\n\n"
        "This position is not remote. On-site in Austin, TX five days a week.\n"
    )
    assert job.work_arrangement == "On-site"
    assert "Remote" not in (job.location or "")


def test_explicit_remote_posting_stays_remote():
    job = _parse(
        "Job Title: Engineer\n\n"
        "This is a remote role. Work from home anywhere in the United States.\n"
    )
    assert job.work_arrangement == "Remote"
