"""Regression for the result-metric requirement in the real bullet validator."""

import pytest

from schemas import SixPointBullet
from services.bullet_validator import BulletValidator


@pytest.mark.parametrize(
    ("result", "outcome", "valid"),
    [
        ("reducing search latency", "for staff who needed reliable catalog updates", False),
        ("reducing search latency by 20%", "for staff needing daily catalog updates", True),
    ],
)
def test_result_requires_a_metric_even_when_context_has_one(result, outcome, valid):
    bullet = SixPointBullet(
        action="Built",
        context="a sample catalog for 12 demonstration teams",
        method="using deterministic fixtures and indexed searches to check common filters",
        result=result,
        impact="improving the daily workflow for staff who maintain records",
        outcome=outcome,
    )

    validation = BulletValidator.validate_bullet(bullet)

    assert validation.has_metrics
    assert validation.quality_score >= 70
    assert 240 <= validation.character_count <= 260
    assert validation.is_valid is valid
    assert ("Result field must contain specific metrics or numbers" in validation.errors) is not valid
