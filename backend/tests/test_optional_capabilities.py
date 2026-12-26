"""Optional dependencies should only disable the features that need them."""

import pytest
from fastapi import HTTPException

from main import health
from routers import streaming
from services import export_service


@pytest.mark.parametrize("pdf, docx", [(True, False), (False, True), (False, False)])
async def test_health_reports_available_exporters(monkeypatch, pdf, docx):
    monkeypatch.setattr(export_service, "FPDF", object() if pdf else None)
    monkeypatch.setattr(export_service, "Document", object() if docx else None)
    features = (await health())["features"]
    assert features["export_pdf"] is pdf
    assert features["export_docx"] is docx
    assert features["export_latex"] is True


def test_streaming_requires_sse_before_starting_response(monkeypatch):
    monkeypatch.setattr(streaming, "EventSourceResponse", None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "unused-test-placeholder")
    with pytest.raises(HTTPException) as exc:
        streaming._get_api_key()
    assert exc.value.status_code == 503
    assert "sse-starlette" in exc.value.detail
