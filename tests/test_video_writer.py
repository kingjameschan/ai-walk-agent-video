from __future__ import annotations

from video_writer import _compact_timesteps, _hud_lines


def test_compact_timesteps_uses_readable_units() -> None:
    assert _compact_timesteps(3_698_688) == "3.70M steps"
    assert _compact_timesteps(93_312) == "93.3K steps"
    assert _compact_timesteps(933) == "933 steps"


def test_hud_is_compact_and_uses_human_strategy_count() -> None:
    entry = {
        "timesteps": 3_698_688,
        "target_speed": 0.8,
        "assist_strength": 0.04,
        "metrics": {
            "longest_alive_seconds": 14.8,
            "best_distance": 13.69,
            "alternating_steps": 30,
            "foot_crossings": 31,
            "falls": 0,
            "goal_distance": None,
        },
    }

    title, progress, training, performance = _hud_lines(entry, 903, 934)

    assert title == "AI Learns to Walk"
    assert progress == "Policy 904 / 934"
    assert training == "Training 3.70M steps  |  Target 0.80 m/s  |  Assist 0.04"
    assert performance == (
        "Upright 14.8 s  |  Distance 13.69 m  |  Alternating steps 30  |  Falls 0"
    )
    assert "fixed seed" not in "".join((title, progress, training, performance)).lower()
    assert "foot order" not in performance.lower()
