"""The regex fallback parser must not invent a company or location."""
from services.job_service import JobService

URL = "https://www.linkedin.com/jobs/view/1"


def _parse(content):
    return JobService(ai_service=None)._parse_content_locally(content, URL)


def test_location_is_not_invented_from_ordinary_prose():
    job = _parse("Senior Engineer needed. Experience in Python and building APIs.")

    assert job.location is None


def test_location_still_found_for_city_and_state():
    job = _parse("We have an office in Austin, TX and hire across the team.")

    assert job.location == "Austin, TX"


def test_company_does_not_swallow_the_title_line():
    job = _parse(
        "Job Title: Backend Engineer\n\nAcme Corp is hiring a backend engineer to build services."
    )

    assert job.company == "Acme Corp"


def test_company_does_not_start_on_the_previous_line():
    job = _parse("Location: Austin, TX\nAcme Corp is hiring a designer for the team.")

    assert job.company == "Acme Corp"


def test_location_does_not_span_a_sentence_boundary():
    job = _parse("Strong experience in Python. Our office is in Austin, TX and we hire.")

    assert job.location == "Austin, TX"


def test_location_keeps_abbreviated_city_names():
    job = _parse("The team sits in St. Louis, MO and hires across the team.")

    assert job.location == "St. Louis, MO"


def test_single_letter_names_are_not_cities():
    job = _parse("Strong skills in C, JS and Go. Our office is in Austin, TX.")

    assert job.location == "Austin, TX"


def test_labelled_location_does_not_run_past_its_line():
    """The 'Location:' pattern used \\s, which matches newlines.

    'Location: Boston, MA' followed by later lines that end in a state code
    came back as one location containing the text in between.
    """
    job = _parse(
        "Location: Boston, MA\n\nAbout the role\nWe build things in Healthcare, US.\n"
    )

    assert job.location == "Boston, MA"


def test_labelled_location_still_found_on_its_own_line():
    assert _parse("Location: Austin, TX\n").location == "Austin, TX"
    assert (
        _parse("Location: Austin, Texas, United States\n").location
        == "Austin, Texas, United States"
    )
    assert _parse("Location: New York, NY | Full-time\n").location == "New York, NY"


def test_company_at_sign_does_not_run_past_its_line():
    """The '@' and 'at' company patterns used \\s in the captured name too.

    A company after '@' or 'at' swallowed the lines that followed it, so the
    name now uses [ \\t]. The gap after the label may still cross a line
    break: a label alone on its line takes the one line after it.
    """
    # A label alone on its line: the value is the one line after it.
    job = _parse("Senior Backend Engineer\n@\nAcme Corp is a great place")

    assert job.company == "Acme Corp is a great place"
    assert _parse("Engineer @Acme Corp\nWe build things").company == "Acme Corp"
    assert _parse("Engineer at Acme Corp\nWe build things").company == "Acme Corp"


def test_company_after_at_sign_still_found_on_its_own_line():
    assert _parse("Senior Backend Engineer @ Acme Corp\n").company == "Acme Corp"
    assert _parse("Software Engineer at Initech Inc\n").company == "Initech Inc"
    assert _parse("Data Engineer @ Hooli & Co\n").company == "Hooli & Co"


def test_location_label_on_its_own_line_still_matches_next_line():
    assert _parse("Location:\nAustin, TX\n").location == "Austin, TX"


def test_location_label_does_not_take_a_prose_line_below_it():
    """A 'Location:' label with no value, followed by prose that ends in a state
    code, used to capture the whole prose line as the location."""
    job = _parse("Location:\nWe are a team in Austin, TX.\n")
    assert job.location == "Austin, TX"

    job = _parse("Location:\nWe build things in Healthcare, US.\n")
    # The prose fallback must not treat an industry name as a city.
    assert job.location is None


def test_labelled_location_keeps_abbreviated_city_names():
    assert _parse("Location: St. Louis, MO\n").location == "St. Louis, MO"


def test_labelled_location_keeps_lowercase_connecting_words():
    assert _parse("Location: King of Prussia, PA\n").location == "King of Prussia, PA"
    assert _parse("Location: Rio de Janeiro, BR\n").location == "Rio de Janeiro, BR"


def test_company_at_word_boundary():
    """'at' inside a word ("Great", "combat") must not start a company."""
    assert _parse("Great Acme is expanding").company == "Linkedin"
    assert _parse("Join the combat Team").company == "Linkedin"
    assert _parse("Senior Engineer at Globex\n").company == "Globex"


def test_labelled_location_keeps_office_suffix():
    assert _parse("Location: Landau office, DE\n").location == "Landau office, DE"


def test_location_fallback_skips_bad_match_and_keeps_later_office():
    text = "We build things in Healthcare, US. Our office is in Austin, TX.\n"
    assert _parse(text).location == "Austin, TX"


def test_location_fallback_prefers_later_office_over_earlier_weak_cue():
    """A cue like "team" or "work" earlier in the line made an industry phrase win,
    and the real office later on the line was never checked."""
    text = "Our team works in Healthcare, US. The office is in Austin, TX.\n"
    assert _parse(text).location == "Austin, TX"

    text = "This job is in Fintech, US. We are based in Denver, CO.\n"
    assert _parse(text).location == "Denver, CO"


def test_location_fallback_ignores_cues_from_an_earlier_sentence():
    text = "Our office is closed on Fridays. We are hiring in Healthcare, US.\n"
    assert _parse(text).location is None


def test_location_fallback_keeps_cues_before_abbreviations():
    assert _parse("Our office near St. Louis is in Clayton, MO.").location == "Clayton, MO"
    assert _parse("Our office at Example Inc. is in Austin, TX.").location == "Austin, TX"
    assert _parse("Our office in the U.S. is in Austin, TX.").location == "Austin, TX"
    assert _parse("Our office serves the U.S. We hire in Healthcare, US.").location is None


def test_location_fallback_treats_street_abbreviation_at_sentence_end_as_boundary():
    text = "Our office is on Main St. We have clients in Healthcare, US."
    assert _parse(text).location is None
