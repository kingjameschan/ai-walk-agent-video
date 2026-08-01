from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import mujoco
from stable_baselines3 import PPO

from video_writer import render_manifest_video
from walk_env import PlanarHumanoidEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AttemptRules:
    ordinary_completion_steps: int = 30
    final_goal_distance: float = 10.0
    final_minimum_alternating_steps: int = 20
    outcome_hold_seconds: float = 0.8
    standing_goal_seconds: float = 3.0
    deadlock_window_seconds: float = 5.0
    progress_epsilon: float = 0.10
    internal_guard_seconds: float = 120.0
    fall_minimum_seconds: float = 0.6
    fall_rest_window_seconds: float = 0.4
    fall_rest_velocity: float = 0.35
    fall_guard_seconds: float = 10.0

    def validate(self) -> None:
        numeric_positive = (
            self.final_goal_distance,
            self.outcome_hold_seconds,
            self.standing_goal_seconds,
            self.deadlock_window_seconds,
            self.progress_epsilon,
            self.internal_guard_seconds,
            self.fall_minimum_seconds,
            self.fall_rest_window_seconds,
            self.fall_rest_velocity,
            self.fall_guard_seconds,
        )
        if any(value <= 0 for value in numeric_positive):
            raise ValueError("distance and timing rules must be positive")
        if self.ordinary_completion_steps < 1 or self.final_minimum_alternating_steps < 1:
            raise ValueError("minimum alternating steps must be positive")


def success_criteria_met(
    distance: float,
    alternating_steps: int,
    goal_distance: float,
    minimum_alternating_steps: int,
) -> bool:
    return distance >= goal_distance and alternating_steps >= minimum_alternating_steps


def standing_success_met(
    target_speed: float, elapsed_seconds: float, standing_goal_seconds: float
) -> bool:
    return target_speed <= 0.05 and elapsed_seconds >= standing_goal_seconds


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_npz(path: Path, qpos: list[np.ndarray], qvel: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(
        temporary,
        qpos=np.asarray(qpos, dtype=np.float32),
        qvel=np.asarray(qvel, dtype=np.float32),
    )
    os.replace(temporary, path)


def _record_attempt(task: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    entry = task["entry"]
    source_metrics = entry.get("metrics") or {}
    target_speed = float(entry.get("target_speed", source_metrics.get("target_speed", 0.0)))
    forward_reward_scale = float(
        entry.get("forward_reward_scale", source_metrics.get("forward_reward_scale", 0.0))
    )
    gait_reward_scale = float(
        entry.get("gait_reward_scale", source_metrics.get("gait_reward_scale", 0.0))
    )
    assist_strength = float(
        entry.get("assist_strength", source_metrics.get("assist_strength", 0.0))
    )
    rules = AttemptRules(**task["rules"])
    is_final = bool(task["is_final"])
    goal_distance = rules.final_goal_distance if is_final else None
    minimum_steps = (
        rules.final_minimum_alternating_steps
        if is_final
        else rules.ordinary_completion_steps
    )
    checkpoint = Path(task["checkpoint"])
    state_path = Path(task["state_path"])
    model = PPO.load(checkpoint, device=task["device"])
    env = PlanarHumanoidEnv(
        max_episode_steps=max(1, int(round(rules.internal_guard_seconds / 0.04))),
        target_speed=target_speed,
        forward_reward_scale=forward_reward_scale,
        gait_reward_scale=gait_reward_scale,
        assist_strength=assist_strength,
        gait_timeout_seconds=None,
    )
    qpos_frames: list[np.ndarray] = []
    qvel_frames: list[np.ndarray] = []
    rewards: list[float] = []
    speeds: list[float] = []
    alternating_steps = 0
    foot_crossings = 0
    best_distance = 0.0
    progress_anchor_distance = 0.0
    last_progress_frame = 0
    last_alternating_step_frame = 0
    outcome: str | None = None
    final_info: dict[str, Any] = {}
    random_actions = int(entry.get("timesteps", 0)) == 0

    try:
        obs, _ = env.reset(seed=int(task["probe_seed"]))
        env.action_space.seed(int(task["probe_seed"]))
        start_x = float(env.data.qpos[env._root_x_qpos_adr])
        initial_qpos, initial_qvel = env.get_state()
        qpos_frames.append(initial_qpos)
        qvel_frames.append(initial_qvel)
        maximum_frames = max(
            1, int(round(rules.internal_guard_seconds / env.control_dt))
        )
        deadlock_window_frames = max(
            1, int(round(rules.deadlock_window_seconds / env.control_dt))
        )

        for _ in range(maximum_frames):
            if random_actions:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            final_info = info
            qpos, qvel = env.get_state()
            qpos_frames.append(qpos)
            qvel_frames.append(qvel)
            rewards.append(float(reward))
            speeds.append(float(info["forward_speed"]))
            alternating_steps += int(info["alternating_step"])
            if info["alternating_step"]:
                last_alternating_step_frame = len(qpos_frames) - 1
            foot_crossings += int(info["foot_crossing"])
            distance = float(info["x_position"]) - start_x
            best_distance = max(best_distance, distance)
            if distance >= progress_anchor_distance + rules.progress_epsilon:
                progress_anchor_distance = distance
                last_progress_frame = len(qpos_frames) - 1

            if terminated:
                if not info["fallen"]:
                    raise RuntimeError("unexpected non-fall terminal state")
                outcome = "fall"
                break
            if truncated:
                raise RuntimeError(
                    "internal guard reached before a complete physical outcome"
                )

            elapsed_seconds = (len(qpos_frames) - 1) * env.control_dt
            if standing_success_met(
                target_speed, elapsed_seconds, rules.standing_goal_seconds
            ):
                outcome = "success"
                break
            if target_speed > 0.05:
                current_frame = len(qpos_frames) - 1
                distance_stalled = (
                    current_frame - last_progress_frame >= deadlock_window_frames
                )
                gait_stalled = (
                    current_frame - last_alternating_step_frame
                    >= deadlock_window_frames
                )
                if distance_stalled or gait_stalled:
                    outcome = "deadlock"
                    break

            if is_final:
                if success_criteria_met(
                    distance,
                    alternating_steps,
                    float(goal_distance),
                    int(minimum_steps),
                ):
                    outcome = "success"
                    break
            elif target_speed > 0.05 and alternating_steps >= int(minimum_steps):
                outcome = "success"
                break

        if outcome is None:
            raise RuntimeError("attempt ended without a complete physical outcome")

        attempt_frames = len(qpos_frames)
        fall_settle_frames = 0
        fall_rest_confirmed = False
        if outcome == "fall":
            minimum_fall_frames = max(
                1, int(round(rules.fall_minimum_seconds / env.control_dt))
            )
            rest_window_frames = max(
                1, int(round(rules.fall_rest_window_seconds / env.control_dt))
            )
            fall_guard_frames = max(
                minimum_fall_frames,
                int(round(rules.fall_guard_seconds / env.control_dt)),
            )
            rest_frames = 0
            env.data.ctrl[:] = 0.0
            for _ in range(fall_guard_frames):
                for _ in range(env.frame_skip):
                    mujoco.mj_step(env.model, env.data)
                qpos, qvel = env.get_state()
                qpos_frames.append(qpos)
                qvel_frames.append(qvel)
                fall_settle_frames += 1
                if np.max(np.abs(qvel)) <= rules.fall_rest_velocity:
                    rest_frames += 1
                else:
                    rest_frames = 0
                if (
                    fall_settle_frames >= minimum_fall_frames
                    and rest_frames >= rest_window_frames
                ):
                    fall_rest_confirmed = True
                    break
            if not fall_rest_confirmed:
                raise RuntimeError("fallen robot did not physically settle before guard")
        hold_frames = max(1, int(round(rules.outcome_hold_seconds / env.control_dt)))
        final_qpos, final_qvel = env.get_state()
        for _ in range(hold_frames):
            qpos_frames.append(final_qpos.copy())
            qvel_frames.append(final_qvel.copy())
    finally:
        env.close()

    _atomic_npz(state_path, qpos_frames, qvel_frames)
    attempt_seconds = max(0.0, (attempt_frames - 1) * 0.04)
    metrics = {
        "longest_alive_seconds": attempt_seconds,
        "attempt_seconds": attempt_seconds,
        "display_seconds": len(qpos_frames) * 0.04,
        "best_distance": best_distance,
        "falls": int(outcome == "fall"),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "probe_seed": int(task["probe_seed"]),
        "random_actions": random_actions,
        "target_speed": target_speed,
        "forward_reward_scale": forward_reward_scale,
        "gait_reward_scale": gait_reward_scale,
        "assist_strength": assist_strength,
        "alternating_steps": alternating_steps,
        "foot_crossings": foot_crossings,
        "outcome": outcome,
        "hold_frames": hold_frames,
        "fall_settle_frames": fall_settle_frames,
        "fall_rest_confirmed": fall_rest_confirmed,
        "goal_distance": goal_distance,
        "minimum_alternating_steps": minimum_steps,
        "internal_guard_seconds": rules.internal_guard_seconds,
        "final_torso_height": float(final_info.get("torso_height", 0.0)),
        "final_torso_pitch": float(final_info.get("torso_pitch", 0.0)),
    }
    return {
        "index": int(task["index"]),
        "state_file": state_path.as_posix(),
        "state_sha256": _sha256(state_path),
        "metrics": metrics,
    }


def _parse_indices(spec: str | None, count: int) -> list[int]:
    if not spec:
        return list(range(count))
    selected: set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            selected.update(range(int(start_text), int(end_text) + 1))
        else:
            selected.add(int(token))
    invalid = sorted(index for index in selected if index < 0 or index >= count)
    if invalid:
        raise ValueError(f"indices outside manifest: {invalid}")
    return sorted(selected)


def replay(args: argparse.Namespace) -> Path:
    source_run = args.source_run.resolve()
    source_manifest_path = source_run / "manifest.json"
    source = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    source_entries = source["updates"]
    indices = _parse_indices(args.indices, len(source_entries))
    rules = AttemptRules(
        ordinary_completion_steps=args.ordinary_completion_steps,
        final_goal_distance=args.final_goal_distance,
        final_minimum_alternating_steps=args.final_minimum_alternating_steps,
        outcome_hold_seconds=args.outcome_hold_seconds,
        standing_goal_seconds=args.standing_goal_seconds,
        deadlock_window_seconds=args.deadlock_window_seconds,
        progress_epsilon=args.progress_epsilon,
        internal_guard_seconds=args.internal_guard_seconds,
        fall_minimum_seconds=args.fall_minimum_seconds,
        fall_rest_window_seconds=args.fall_rest_window_seconds,
        fall_rest_velocity=args.fall_rest_velocity,
        fall_guard_seconds=args.fall_guard_seconds,
    )
    rules.validate()

    run_dir = PROJECT_ROOT / "runs" / args.run_id
    for name in ("states", "recordings", "output"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    source_hash = _sha256(source_manifest_path)
    config = {
        "source_manifest_sha256": source_hash,
        "rules": asdict(rules),
        "indices": indices,
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("replay_config") != config:
            raise RuntimeError("existing replay manifest uses different inputs or rules")
    else:
        manifest = {
            "schema_version": 3,
            "run_id": args.run_id,
            "created_at": datetime.now().astimezone().isoformat(),
            "environment": source.get("environment"),
            "algorithm": source.get("algorithm"),
            "probe_seed": source.get("probe_seed", 731),
            "total_updates": source.get("total_updates", len(source_entries) - 1),
            "output_filename": "humanoid_learns_to_walk_complete_attempt_v3.mp4",
            "replay_mode": "complete_physical_outcome_without_editorial_cap",
            "replay_config": config,
            "updates": [],
        }
        _atomic_json(manifest_path, manifest)

    completed = {int(entry["source_index"]) for entry in manifest["updates"]}
    tasks: list[dict[str, Any]] = []
    final_source_index = len(source_entries) - 1
    for index in indices:
        if index in completed:
            continue
        entry = source_entries[index]
        checkpoint = (source_run / entry["checkpoint"]).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint missing for index {index}: {checkpoint}")
        state_path = run_dir / "states" / f"update_{int(entry['update']):04d}.npz"
        tasks.append(
            {
                "index": index,
                "entry": entry,
                "checkpoint": str(checkpoint),
                "state_path": str(state_path),
                "probe_seed": int(source.get("probe_seed", 731)),
                "rules": asdict(rules),
                "is_final": index == final_source_index,
                "device": args.device,
            }
        )

    failures: list[str] = []
    if tasks:
        with ProcessPoolExecutor(max_workers=min(2, max(1, args.workers))) as executor:
            futures = {executor.submit(_record_attempt, task): task for task in tasks}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    source_entry = dict(source_entries[result["index"]])
                    relative_state = Path(result["state_file"]).relative_to(run_dir).as_posix()
                    source_entry.update(
                        {
                            "source_index": result["index"],
                            "display_update": int(source_entry["update"]),
                            "display_total_updates": int(manifest["total_updates"]),
                            "state_file": relative_state,
                            "state_sha256": result["state_sha256"],
                            "metrics": result["metrics"],
                            "target_speed": result["metrics"]["target_speed"],
                            "forward_reward_scale": result["metrics"]["forward_reward_scale"],
                            "gait_reward_scale": result["metrics"]["gait_reward_scale"],
                            "assist_strength": result["metrics"]["assist_strength"],
                        }
                    )
                    manifest["updates"].append(source_entry)
                    manifest["updates"].sort(key=lambda item: int(item["source_index"]))
                    _atomic_json(manifest_path, manifest)
                    print(
                        f"replayed {len(manifest['updates'])}/{len(indices)} "
                        f"update={source_entry['update']} outcome={result['metrics']['outcome']} "
                        f"seconds={result['metrics']['display_seconds']:.2f}",
                        flush=True,
                    )
                except Exception as exc:
                    failures.append(f"index={task['index']}: {exc}")
    if failures:
        raise RuntimeError("replay failures:\n" + "\n".join(failures))
    if len(manifest["updates"]) != len(indices):
        raise RuntimeError("replay manifest is incomplete")

    if args.skip_render:
        return run_dir
    output = render_manifest_video(
        run_dir,
        width=args.width,
        height=args.height,
        fps=25,
        transition_seconds=args.transition_seconds,
    )
    print(f"video={output}", flush=True)
    return run_dir


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay every saved PPO policy as one complete, non-resetting attempt."
    )
    parser.add_argument("source_run", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--indices")
    parser.add_argument("--ordinary-completion-steps", type=int, default=30)
    parser.add_argument("--final-goal-distance", type=float, default=10.0)
    parser.add_argument("--final-minimum-alternating-steps", type=int, default=20)
    parser.add_argument("--outcome-hold-seconds", type=float, default=0.8)
    parser.add_argument("--standing-goal-seconds", type=float, default=3.0)
    parser.add_argument("--deadlock-window-seconds", type=float, default=5.0)
    parser.add_argument("--progress-epsilon", type=float, default=0.10)
    parser.add_argument("--internal-guard-seconds", type=float, default=120.0)
    parser.add_argument("--fall-minimum-seconds", type=float, default=0.6)
    parser.add_argument("--fall-rest-window-seconds", type=float, default=0.4)
    parser.add_argument("--fall-rest-velocity", type=float, default=0.35)
    parser.add_argument("--fall-guard-seconds", type=float, default=10.0)
    parser.add_argument("--transition-seconds", type=float, default=0.24)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.workers > 2:
        parser.error("workers must be 1 or 2")
    return args


def main(argv: list[str] | None = None) -> int:
    replay(parse_args(sys.argv[1:] if argv is None else argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
