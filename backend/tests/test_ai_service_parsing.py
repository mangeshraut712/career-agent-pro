"""Local (no-LLM) parsing helpers in AIService.

The service is built with __new__ so no API client or key is involved; these
helpers only use their arguments.
"""
import pytest

from services.ai_service import AIService

FENCE = "```"


@pytest.fixture
def service():
    return AIService.__new__(AIService)


# --- fences


def test_strip_fences_keeps_the_word_json_inside_the_body(service):
    raw = FENCE + 'json\n{"skills": ["jsonschema", "JSON", "json-ld"]}\n' + FENCE
    assert service._strip_fences(raw) == '{"skills": ["jsonschema", "JSON", "json-ld"]}'


def test_strip_fences_drops_any_language_tag_or_none(service):
    assert service._strip_fences(FENCE + "text\nDear Hiring Manager,\n" + FENCE) == "Dear Hiring Manager,"
    assert service._strip_fences(FENCE + '\n{"a": 1}\n' + FENCE) == '{"a": 1}'
    assert service._strip_fences(FENCE + 'JSON {"a": 1}' + FENCE) == '{"a": 1}'


def test_strip_fences_takes_the_first_block_and_leaves_plain_text(service):
    assert service._strip_fences('Here:\n' + FENCE + 'json\n[1]\n' + FENCE + '\nThanks') == "[1]"
    letter = "I built json APIs for payments."
    assert service._strip_fences(letter) == letter


# --- experience

EXPERIENCE = """Acme Corp, San Francisco, CA
Senior Engineer Jan 2020 - Present
• Led migration of billing to event sourcing
• short
Beta Inc
Engineer 2017 - 2019
- Built ingestion pipeline handling 2M events/day
Gamma Labs, Remote
Intern Sept. 2016 to Dec 2016
"""


def test_experience_entries_split_on_date_lines(service):
    entries = service._parse_experience(EXPERIENCE)
    assert [e["company"] for e in entries] == ["Acme Corp", "Beta Inc", "Gamma Labs"]
    assert entries[0]["location"] == "San Francisco, CA"
    assert entries[0]["duration"] == "Jan 2020 - Present"
    # Bullets of 15 characters or fewer are dropped.
    assert entries[0]["description"] == "Led migration of billing to event sourcing"
    assert entries[2]["location"] == "Remote"
    assert entries[2]["duration"] == "Sept. 2016 - Dec 2016"


def test_a_role_before_a_bare_year_is_not_read_as_a_month(service):
    beta = service._parse_experience(EXPERIENCE)[1]
    assert beta["role"] == "Engineer"
    assert beta["duration"] == "2017 - 2019"
    assert beta["description"] == "Built ingestion pipeline handling 2M events/day"


def test_experience_without_dates_is_empty(service):
    assert service._parse_experience("Acme Corp\n• did things for a long time") == []


# --- education


def test_education_keeps_the_degree_connector(service):
    entries = service._parse_education(
        "Drexel University\nMaster of Science in Computer Science 2023 GPA: 3.8\n"
    )
    assert entries == [{
        "institution": "Drexel University",
        "degree": "Master of Science in Computer Science",
        "graduation_year": "2023",
        "gpa": "3.8",
    }]


def test_education_reads_dotted_abbreviations_with_their_field(service):
    entries = service._parse_education(
        "Savitribai Phule Pune University\nB.E. in Computer Engineering, 2019\n"
    )
    assert entries[0]["institution"] == "Savitribai Phule Pune University"
    assert entries[0]["degree"] == "B.E. in Computer Engineering"
    assert entries[0]["graduation_year"] == "2019"


def test_education_without_a_connector_reads_as_in(service):
    entries = service._parse_education("Wharton School\nMBA Finance 2021")
    assert entries[0]["degree"] == "MBA in Finance"


# --- skills


def test_skills_split_on_separators_dedupe_and_drop_parentheticals(service):
    text = "Languages: Python, TypeScript (advanced)\nTools: Docker | Kubernetes • Python"
    assert service._parse_skills(text) == ["Python", "TypeScript", "Docker", "Kubernetes"]


def test_short_skill_names_are_kept(service):
    assert service._parse_skills("Languages: Go, C, R, Qt\n- , / ,") == ["Go", "C", "R", "Qt"]


def test_skills_are_capped_at_25(service):
    text = ", ".join(f"Skill{i}" for i in range(40))
    assert len(service._parse_skills(text)) == 25


# --- projects


def test_project_names_keep_words_before_a_year(service):
    text = (
        "Remote\n"
        "Resume Parser (Python, spaCy) 2023\n"
        "• Parsed 10k resumes\n"
        "Chat Builder Jan 2024 - Present\n"
        "- Shipped streaming API\n"
        "Not a project line\n"
    )
    projects = service._parse_projects(text)
    assert [p["name"] for p in projects] == ["Resume Parser", "Chat Builder"]
    assert projects[0]["description"] == "Parsed 10k resumes"
    assert projects[1]["description"] == "Shipped streaming API"


def test_monthly_progress_note_is_not_a_project_heading(service):
    assert service._parse_projects("Reported Jan 2024 - 20% improvement") == []


@pytest.mark.parametrize("heading, expected", [
    ("2048 Game (JavaScript)", "2048 Game"),
    ("World 2024 Cup (Go)", "World 2024 Cup"),
    ("Marching 2024 Challenge (C)", "Marching 2024 Challenge"),
    ("Chat Builder Jan 2024 - Present", "Chat Builder"),
    ("Resume Parser (Python) 2023", "Resume Parser"),
    ("Widget (C) 2021 – 2022", "Widget"),
    ("Widget (C) 2021 — 2022", "Widget"),
    ("Widget (C) 2021 to 2022", "Widget"),
    ("Widget (C) 2021 to Present", "Widget"),
    ("Widget (C) 2021-22", "Widget"),
    ("Widget (C) 2021 – 22.", "Widget"),
    ("Widget (C) 2021.", "Widget"),
    ("Widget (C) 2021 - 2022,", "Widget"),
    ("Widget (C) 2021 to Present.", "Widget"),
    ("Season 2021-22 Dashboard (C)", "Season 2021-22 Dashboard"),
    ("World 2024.2 (C)", "World 2024.2"),
    ("World 2024 Tour (C)", "World 2024 Tour"),
    ("Widget (C) 2021 - Present", "Widget"),
    ("Widget Sept. 2021 – October 2022", "Widget"),
    ("May 2024 Election Map (Python)", "May 2024 Election Map"),
    ("Atlas Jan 2023 Forecast (R) 2024", "Atlas Jan 2023 Forecast"),
    ("March 2020 Archive (Go) Jan 2021 - Current", "March 2020 Archive"),
    ("Chat Builder Jan 2024 — Present", "Chat Builder"),
    ("Chat Builder Jan 2024 to Feb. 2025", "Chat Builder"),
    ("Widget (C) Sept. 2021 – 2022.", "Widget"),
    ("Transit Map Jan 2024 - Present | Python, Go", "Transit Map"),
    ("Transit Map (Go) Jan 2024 - May 2025 Remote", "Transit Map"),
    ("Transit Map (Go) Jan 2024 - Now", "Transit Map"),
    ("Transit Map May 2024 to Now, Boston", "Transit Map"),
    ("Transit Map (Go) Jan 2024 | Remote", "Transit Map"),
    ("Transit Map (Go) 2024 — Now", "Transit Map"),
    ("Project 2048 (C) 2023", "Project 2048"),
])
def test_project_dates_preserve_title_numbers(service, heading, expected):
    projects = service._parse_projects(heading + "\n• Implemented a demo")
    assert [project["name"] for project in projects] == [expected]


@pytest.mark.parametrize("text, expected", [
    ("Skills: 2020, 5, Python", ["Python"]),
    ("日本語, हिन्दी", ["日本語", "हिन्दी"]),
    ("Go|C|R|Qt|C++|3D", ["Go", "C", "R", "Qt", "C++", "3D"]),
    ("C,C,---", ["C"]),
    ("a" * 40, []),
])
def test_skill_tokens_require_letters(service, text, expected):
    assert service._parse_skills(text) == expected


def test_fences_preserve_opening_prose(service):
    for body in ("JSON is the format", "Hello\nDear hiring manager", "json-ld matters"):
        assert service._strip_fences(FENCE + body + FENCE) == body


def test_period_after_job_title_is_not_a_month(service):
    entry = service._parse_experience("Acme\nMarketing. 2020 - 2022")[0]
    assert entry["role"] == "Marketing."
    assert entry["duration"] == "2020 - 2022"


@pytest.mark.parametrize("suffix", ["GPA 3.8", "Expected 2025", "Graduated 2020"])
def test_degree_does_not_include_status_or_gpa(service, suffix):
    entry = service._parse_education("Example University\nB.S. " + suffix)[0]
    assert entry["degree"] == "B.S."


@pytest.mark.parametrize("title", [
    "Jan 2020 – Feb 2021 Dashboard",
    "Census Jan 2020 – Feb 2021 Trends",
    "Jan 2020 | Economic Review",
    "Season 2021 • Results Explorer",
    "Season 2021-22 | Results Explorer",
    "Jan 2020 – Feb 2021 | Benchmark",
])
@pytest.mark.parametrize("suffix", ["", " Mar 2022 - Now"])
def test_dates_inside_project_titles_survive_metadata(service, title, suffix):
    projects = service._parse_projects(f"{title} (R){suffix}")
    assert [p["name"] for p in projects] == [title]


def test_date_range_in_project_prose_is_not_a_second_heading(service):
    text = "Transit Map (Go)\nUsed data from Jan 2022 to May 2023 for route planning."
    projects = service._parse_projects(text)
    assert [p["name"] for p in projects] == ["Transit Map"]
    assert projects[0]["description"] == "Used data from Jan 2022 to May 2023 for route planning."


@pytest.mark.parametrize("header, name", [
    ("Map Jan 2024 - May 2025 | Go", "Map"),
    ("Map Jan 2024 - Present • Google Cloud", "Map"),
    ("Map (Python) Jan 2024 - May 2025 Boston, MA", "Map"),
    ("Map Jan 2024 to Current, San Jose, CA", "Map"),
    ("Map | Jan 2024 - May 2025 | TypeScript", "Map"),
    ("Census Jan 2020 – Feb 2021 Trends", "Census Jan 2020 – Feb 2021 Trends"),
    ("Jan 2020 – Feb 2021 Dashboard", "Jan 2020 – Feb 2021 Dashboard"),
    ("Census Jan 2020 – Feb 2021 Trends (R) 2024", "Census Jan 2020 – Feb 2021 Trends"),
])
def test_dated_project_keeps_its_own_bullets(service, header, name):
    projects = service._parse_projects(f"First (R)\n• First result\n{header}\n• Second result")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", "First result"),
        (name, "Second result"),
    ]


def test_dated_sentence_before_a_bullet_stays_with_its_project(service):
    text = "Maps (R)\nUsed data from Jan 2024 to May 2025 for planning.\n• Built the index"
    projects = service._parse_projects(text)
    assert [p["name"] for p in projects] == ["Maps"]
    assert projects[0]["description"].endswith("for planning. | Built the index")


@pytest.mark.parametrize("date", ["Jan 2024", "2024", "2022-24", "Jan 2022 – Feb 2024"])
@pytest.mark.parametrize("metadata", ["| Python, Go", "Python, Go", "• Tech Stack: React Native", "Tech Stack: Ruby", "| Google Cloud"])
def test_project_date_forms_share_trailing_metadata_rules(service, date, metadata):
    projects = service._parse_projects(f"Route Planner (R) {date} {metadata}")
    assert [project["name"] for project in projects] == ["Route Planner"]


@pytest.mark.parametrize("divider", ["|", "•"])
@pytest.mark.parametrize("prefix", ["", "Census "])
def test_range_inside_divided_title_survives_remote_and_bullets(service, divider, prefix):
    name = f"{prefix}Jan 2020 – Feb 2021 {divider} Regional Trends"
    projects = service._parse_projects(f"Maps (Go)\n{name}\nRemote\n• Built an index")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("Maps", ""), (name, "Built an index"),
    ]


@pytest.mark.parametrize("sentence", [
    "Used data from Jan 2024 to May 2025 for planning",
    "Used data from Jan 2024 to May 2025",
    "Analyzed Jan 2024 – Feb 2025 sales across the region",
    "Our team analyzed Jan 2024 to Mar 2024 route data",
    "The dataset covers Jan 2024 to Mar 2024 for all districts",
    "Data Jan 2024 to Mar 2024 was used for planning",
    "The study spanned Jan 2024 to Mar 2024 before launch",
])
def test_unpunctuated_range_in_prose_does_not_take_the_next_bullet(service, sentence):
    projects = service._parse_projects(f"Maps (R)\n{sentence}\n• Built the index")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("Maps", f"{sentence} | Built the index"),
    ]


@pytest.mark.parametrize("heading, expected", [
    ("Maps Jan 2020 - Feb 2021 | Tech Stack: SQL Server 2022", "Maps"),
    ("Maps (C) Jan 2020 - Feb 2021 • Tools: Studio 2023", "Maps"),
    ("Maps Jan 2020 - Feb 2021 | Tech Stack: Visual Studio May 2024", "Maps"),
    ("Census Jan 2020 - Feb 2021 | regional trends 2024 edition", "Census Jan 2020 - Feb 2021 | regional trends 2024 edition"),
    ("Census Jan 2020 - Feb 2021 regional trends", "Census Jan 2020 - Feb 2021 regional trends"),
    ("Transit map Jan 2020 - Feb 2021 regional trends", "Transit map Jan 2020 - Feb 2021 regional trends"),
    ("Census Jan 2020 - Feb 2021 | local atlas", "Census Jan 2020 - Feb 2021 | local atlas"),
])
def test_project_range_with_later_dates_or_lowercase_subtitle(service, heading, expected):
    projects = service._parse_projects(f"First (R)\n{heading}\n• Second result")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", ""), (expected, "Second result"),
    ]


def test_later_year_does_not_hide_a_range_in_project_prose(service):
    note = "Compared data from Jan 2020 to Feb 2021 against 2024 records"
    projects = service._parse_projects(f"Maps (R)\n{note}\n• Built an index")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("Maps", f"{note} | Built an index"),
    ]


@pytest.mark.parametrize("prefix, subtitle", [
    ("Student Led", "regional outcomes"),
    ("Community Built Atlas", "local trends"),
    ("Land Use", "regional maps"),
    ("Insurance Cover", "plan comparison"),
    ("Bridge Span", "district report"),
    ("Census", "Will County"),
    ("Land use", "district maps"),
])
def test_dated_title_words_are_not_sentence_predicates(service, prefix, subtitle):
    title = f"{prefix} Jan 2020 - Feb 2021 {subtitle}"
    projects = service._parse_projects(f"First (Go)\n{title}\n• Published report")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", ""), (title, "Published report"),
    ]


@pytest.mark.parametrize("result", [
    "was 12%", "was $500", "is Python", "wasn't available", "isn’t final", "won’t change",
])
def test_dated_result_stays_with_project_regardless_of_value_format(service, result):
    note = f"Revenue Jan 2020 - Feb 2021 {result}"
    projects = service._parse_projects(f"Forecast (R)\n{note}\n• Modeled growth")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("Forecast", f"{note} | Modeled growth"),
    ]


def test_unknown_heading_breaks_project_bullet_ownership(service):
    text = "First (Go)\n• Built the first map\nSecond Project\n• Built a different map\nThird (R)\n• Forecast"
    projects = service._parse_projects(text)
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", "Built the first map"), ("Second Project", "Built a different map"), ("Third", "Forecast"),
    ]


@pytest.mark.parametrize("metadata", [
    "Jan 2024 - Present | Remote", "Jan 2024 - Present | Go", "Jan 2024 - Present Boston, MA",
    "Jan 2024 - Present | Tech Stack: Python", "2024 - Present | Hybrid", "Jan 2024 - Present",
])
def test_standalone_project_metadata_keeps_bullets(service, metadata):
    projects = service._parse_projects(f"First (R)\n{metadata}\n• First result")
    assert [(p["name"], p["description"]) for p in projects] == [("First", "First result")]


def test_action_word_can_start_a_dated_title(service):
    title = "Built Dashboard Jan 2024 - Feb 2025 v2"
    projects = service._parse_projects(f"First (R)\n{title}\n• Added reports")
    assert [(p["name"], p["description"]) for p in projects] == [("First", ""), (title, "Added reports")]


def test_grouped_skill_categories_and_list_markers(service):
    skills = service._parse_skills("Languages, Frameworks: Python, Go\n- C++\n○ R\n• Qt, Tools: Docker")
    assert skills == ["Python", "Go", "C++", "R", "Qt", "Docker"]


@pytest.mark.parametrize("line, expected", [
    ("• Built dashboards\nfor regional teams", "Built dashboards for regional teams"),
    ("An interactive map for local teams.", "An interactive map for local teams."),
    ("Built a searchable index", "Built a searchable index"),
])
def test_wrapped_project_prose_keeps_later_bullets(service, line, expected):
    projects = service._parse_projects(f"First (Go)\n{line}\n• Published results")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", f"{expected} | Published results"),
    ]


def test_wrapping_an_omitted_bullet_does_not_change_the_last_kept_bullet(service):
    text = "First (Go)\n• One\n• Two\n• Three\n• Four\ncontinued on the next line\nSecond (R)\n• Five"
    projects = service._parse_projects(text)
    assert [p["description"] for p in projects] == ["One | Two | Three", "Five"]


@pytest.mark.parametrize("heading", ["Managed Services Portal", "Built Dashboard", "Improved Transit Map"])
def test_action_led_title_does_not_move_bullets_into_previous_project(service, heading):
    text = f"First (Go)\n• First result\n{heading}\n• Other result\nLast (R)\n• Final result"
    projects = service._parse_projects(text)
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", "First result"), (heading, "Other result"), ("Last", "Final result"),
    ]


@pytest.mark.parametrize("sentence", ["Used AWS", "Built REST APIs", "Integrated Google Cloud"])
def test_capitalized_object_stays_in_open_project(service, sentence):
    projects = service._parse_projects(f"Map (Go)\n{sentence}\n• Added routes")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("Map", f"{sentence} | Added routes"),
    ]


@pytest.mark.parametrize("prefix,title", [
    ("", "Managed Services Portal"),
    ("Built a route picker.\n", "Built Dashboard"),
    ("Jan 2024 - Present | Remote\n", "Improved Transit Map"),
    ("• Added routes\n", "Built C++"),
    ("• Added routes\n", "Data Pipeline, ML"),
])
def test_plain_project_title_owns_its_bullets_after_any_row(service, prefix, title):
    projects = service._parse_projects(f"Map (Go)\n{prefix}{title}\n• Published report")
    assert [p["name"] for p in projects] == ["Map", title]
    assert projects[1]["description"] == "Published report"
    assert "Published report" not in projects[0]["description"]


@pytest.mark.parametrize("location", ["Boston, MA", "San Jose, CA", "St. Louis, MO", "O’Fallon, IL", "Winston-Salem, NC"])
def test_city_and_state_remain_project_metadata(service, location):
    projects = service._parse_projects(f"Map (Go)\n{location}\n• Added routes")
    assert [(p["name"], p["description"]) for p in projects] == [("Map", "Added routes")]


@pytest.mark.parametrize("sentence", [
    "Integrated Google Cloud Storage", "Used React Native Components",
    "Built Docker Images", "Used Qgis Desktop",
])
def test_technology_phrase_is_an_introductory_description(service, sentence):
    projects = service._parse_projects(f"Map (Go)\n{sentence}\n• Added routes", skills=["Qgis"])
    assert [(p["name"], p["description"]) for p in projects] == [
        ("Map", f"{sentence} | Added routes"),
    ]


@pytest.mark.parametrize("title", ["Built Rusty Dashboard", "Managed Golden Gate", "Improved Cloud Map"])
def test_tool_substrings_are_not_technology_phrases(service, title):
    projects = service._parse_projects(f"First (R)\n{title}\n• Second result")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", ""), (title, "Second result"),
    ]


@pytest.mark.parametrize("row", [
    "Programming Languages, Frameworks: Python, React",
    "• Web Development Languages, UI Frameworks, Libraries: Python, React",
    "Python, Tools: React",
])
def test_compound_labels_strip_whole_categories_only(service, row):
    assert service._parse_skills(row) == ["Python", "React"]


@pytest.mark.parametrize("gap", ["  ", "\t", "\u00a0\u00a0"])
def test_multiword_skill_spacing_matches_project_text(service, gap):
    skill = f"Map{gap}Studio"
    text = f"Atlas (R)\nUsed {skill}\n• Published results"
    projects = service._parse_projects(text, skills=[skill])
    assert [(p["name"], p["description"]) for p in projects] == [
        ("Atlas", f"Used {skill} | Published results"),
    ]


@pytest.mark.parametrize("row", [
    ".NET Frameworks, Libraries: C#, Go",
    "Node.js Platforms, C# Tools: C#, Go",
    "Development: Programming Languages, Frameworks: C#, Go",
    "Technical: Backend: .NET Languages, UI Frameworks: C#, Go",
    "C#, Tools: Go",
])
def test_punctuated_and_nested_category_labels_keep_only_skills(service, row):
    assert service._parse_skills(row) == ["C#", "Go"]


@pytest.mark.parametrize("note", [
    "Analyzed Jan 2020 to Feb 2021",
    "The dataset covers Jan 2020 to Feb 2021",
    "Our team tracked Jan 2020 - Feb 2021",
    "Used data from Jan 2020 to Feb 2021",
])
def test_range_at_end_of_sentence_keeps_bullet_ownership(service, note):
    projects = service._parse_projects(f"First (Go)\n{note}\n• Validated the results")
    assert [(p["name"], p["description"]) for p in projects] == [
        ("First", f"{note} | Validated the results"),
    ]


@pytest.mark.parametrize("note", ["Analyzed\tJan 2020 to Feb 2021", "The dataset\tcovers Jan 2020 to Feb 2021"])
def test_tab_separated_date_prose(service, note):
    projects = service._parse_projects(f"First (Go)\n{note}\n• Confirmed")
    assert [(p["name"], p["description"]) for p in projects] == [("First", f"{note} | Confirmed")]


def test_parenthesized_technology_disambiguates_action_title(service):
    projects = service._parse_projects("Managed (Go) Jan 2020 to Feb 2021\n• Confirmed")
    assert [(p["name"], p["description"]) for p in projects] == [("Managed", "Confirmed")]
