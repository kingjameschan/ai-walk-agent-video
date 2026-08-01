from __future__ import annotations

from video_writer import _compact_timesteps, _hud_lines


def test_compact_timesteps_uses_readable_units() -> None:
    assert _compact_timesteps(3_698_688) == "369.9 万步"
    assert _compact_timesteps(93_312) == "9.3 万步"
    assert _compact_timesteps(933) == "933 步"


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

    assert title == "AI 学习走路"
    assert progress == "策略 904 / 934"
    assert training == "训练 369.9 万步  ·  目标 0.80 m/s  ·  辅助 0.04"
    assert performance == "站立 14.8 s  ·  位移 13.69 m  ·  交替换步 30  ·  摔倒 0"
    assert "固定种子" not in "".join((title, progress, training, performance))
    assert "脚序" not in performance
