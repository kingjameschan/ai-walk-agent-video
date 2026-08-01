from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from replay_single_attempts import (  # noqa: E402
    AttemptRules,
    _parse_indices,
    standing_success_met,
    success_criteria_met,
)


def test_success_requires_distance_and_real_alternating_steps() -> None:
    assert not success_criteria_met(3.1, 5, 3.0, 6)
    assert not success_criteria_met(2.9, 8, 3.0, 6)
    assert success_criteria_met(3.0, 6, 3.0, 6)


def test_attempt_rules_reject_non_positive_timing() -> None:
    with pytest.raises(ValueError):
        AttemptRules(outcome_hold_seconds=0.0).validate()


def test_ordinary_attempts_have_no_distance_or_editorial_time_limit() -> None:
    rules = asdict(AttemptRules())
    assert "goal_distance" not in rules
    assert "maximum_seconds" not in rules
    assert rules["ordinary_completion_steps"] == 30
    assert rules["internal_guard_seconds"] == 120.0


def test_standing_stage_uses_its_own_result_driven_goal() -> None:
    assert not standing_success_met(0.0, 2.99, 3.0)
    assert standing_success_met(0.0, 3.0, 3.0)
    assert not standing_success_met(0.8, 10.0, 3.0)


def test_index_selection_supports_ranges_and_rejects_out_of_bounds() -> None:
    assert _parse_indices("0-2,5,7-8", 10) == [0, 1, 2, 5, 7, 8]
    with pytest.raises(ValueError):
        _parse_indices("10", 10)
