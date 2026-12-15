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


def test_place_name_ending_in_no_does_not_negate_the_arrangement():
    """'Fresno' and 'San Bruno' end in 'no', which was read as a negation.

    A posting whose arrangement follows such a place name lost its Remote or
    Hybrid label.
    """
    remote = _parse("Job Title: Engineer\nLocation: Fresno\nRemote\n")
    assert remote.work_arrangement == "Remote"

    hybrid = _parse("Job Title: Engineer\nLocation: San Bruno\nHybrid\n")
    assert hybrid.work_arrangement == "Hybrid"


def test_real_negations_are_still_negations():
    for text in (
        "This position is not remote.",
        "This is a non-remote role.",
        "This isn't a remote job.",
        "You cannot work from home in this role.",
        "You can't work from home in this role.",
    ):
        job = _parse("Job Title: Accountant\n\n" + text + "\n")
        assert job.work_arrangement != "Remote", text


def test_typographic_negations_do_not_override_on_site():
    for text in (
        "This isn’t a remote job.",
        "You can’t work from home.",
        "These positions aren’t hybrid.",
        "This is a non‑remote position.",
    ):
        job = _parse("Job Title: Accountant\n\n" + text + " On-site in Austin, TX.\n")
        assert job.work_arrangement == "On-site", text


def test_typographic_negation_only_applies_to_its_own_mention():
    job = _parse("Job Title: Analyst\n\nThis isn’t hybrid. Fully remote.\n")
    assert job.work_arrangement == "Remote"
