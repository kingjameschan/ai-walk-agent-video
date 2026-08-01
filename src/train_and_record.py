from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from video_writer import render_manifest_video
from walk_env import PlanarHumanoidEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WALK_SPEED = 0.80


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
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _make_env(seed: int, rank: int) -> Callable[[], PlanarHumanoidEnv]:
    def init() -> PlanarHumanoidEnv:
        env = PlanarHumanoidEnv()
        env.reset(seed=seed + rank)
        return env

    return init


def _make_vec_env(n_envs: int, seed: int) -> VecEnv:
    factories = [_make_env(seed, rank) for rank in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(factories)
    return SubprocVecEnv(factories, start_method="spawn")


def _evaluate_policy(
    model: PPO,
    state_path: Path,
    probe_seconds: float,
    probe_seed: int,
    random_actions: bool,
    target_speed: float,
    forward_reward_scale: float,
    gait_reward_scale: float,
    assist_strength: float,
) -> dict[str, Any]:
    env = PlanarHumanoidEnv(
        max_episode_steps=2_000,
        target_speed=target_speed,
        forward_reward_scale=forward_reward_scale,
        gait_reward_scale=gait_reward_scale,
        assist_strength=assist_strength,
    )
    probe_frames = max(1, int(round(probe_seconds / env.control_dt)))
    hold_frames_after_fall = max(2, int(round(0.32 / env.control_dt)))
    qpos_frames: list[np.ndarray] = []
    qvel_frames: list[np.ndarray] = []
    obs, _ = env.reset(seed=probe_seed)
    episode_start_x = float(env.data.qpos[env._root_x_qpos_adr])
    episode_alive = 0
    hold_remaining = 0
    falls = 0
    best_distance = 0.0
    longest_alive = 0
    rewards: list[float] = []
    speeds: list[float] = []
    alternating_steps = 0
    foot_crossings = 0
    gait_timeouts = 0
    ended_episodes = 0

    try:
        while len(qpos_frames) < probe_frames:
            if hold_remaining > 0:
                qpos, qvel = env.get_state()
                qpos_frames.append(qpos)
                qvel_frames.append(qvel)
                hold_remaining -= 1
                if hold_remaining == 0:
                    obs, _ = env.reset(seed=probe_seed + ended_episodes)
                    episode_start_x = float(env.data.qpos[env._root_x_qpos_adr])
                    episode_alive = 0
                continue

            if random_actions:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            qpos, qvel = env.get_state()
            qpos_frames.append(qpos)
            qvel_frames.append(qvel)
            episode_alive += 1
            rewards.append(float(reward))
            speeds.append(float(info["forward_speed"]))
            alternating_steps += int(info["alternating_step"])
            foot_crossings += int(info["foot_crossing"])
            distance = float(info["x_position"]) - episode_start_x
            best_distance = max(best_distance, distance)

            if terminated or truncated:
                longest_alive = max(longest_alive, episode_alive)
                if terminated:
                    ended_episodes += 1
                    falls += int(info["fallen"])
                    gait_timeouts += int(info["gait_timeout"])
                    hold_remaining = min(
                        hold_frames_after_fall, probe_frames - len(qpos_frames)
                    )
                else:
                    ended_episodes += 1
                    obs, _ = env.reset(seed=probe_seed + ended_episodes)
                    episode_start_x = float(env.data.qpos[env._root_x_qpos_adr])
                    episode_alive = 0
        longest_alive = max(longest_alive, episode_alive)
    finally:
        env.close()

    state_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        state_path,
        qpos=np.asarray(qpos_frames, dtype=np.float32),
        qvel=np.asarray(qvel_frames, dtype=np.float32),
    )
    return {
        "longest_alive_seconds": longest_alive * 0.04,
        "best_distance": best_distance,
        "falls": falls,
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "probe_seconds": probe_seconds,
        "probe_seed": probe_seed,
        "random_actions": random_actions,
        "target_speed": target_speed,
        "forward_reward_scale": forward_reward_scale,
        "gait_reward_scale": gait_reward_scale,
        "assist_strength": assist_strength,
        "alternating_steps": alternating_steps,
        "foot_crossings": foot_crossings,
        "gait_timeouts": gait_timeouts,
    }


def _record_update(
    model: PPO,
    run_dir: Path,
    manifest: dict[str, Any],
    update: int,
    probe_seconds: float,
    probe_seed: int,
    target_speed: float,
    forward_reward_scale: float,
    gait_reward_scale: float,
    assist_strength: float,
) -> None:
    checkpoint_path = run_dir / "checkpoints" / f"update_{update:04d}.zip"
    state_path = run_dir / "states" / f"update_{update:04d}.npz"
    model.save(checkpoint_path)
    metrics = _evaluate_policy(
        model,
        state_path,
        probe_seconds=probe_seconds,
        probe_seed=probe_seed,
        random_actions=update == 0 and model.num_timesteps == 0,
        target_speed=target_speed,
        forward_reward_scale=forward_reward_scale,
        gait_reward_scale=gait_reward_scale,
        assist_strength=assist_strength,
    )
    manifest["updates"].append(
        {
            "update": update,
            "timesteps": int(model.num_timesteps),
            "checkpoint": checkpoint_path.relative_to(run_dir).as_posix(),
            "checkpoint_sha256": _sha256(checkpoint_path),
            "state_file": state_path.relative_to(run_dir).as_posix(),
            "metrics": metrics,
            "target_speed": target_speed,
            "forward_reward_scale": forward_reward_scale,
            "gait_reward_scale": gait_reward_scale,
            "assist_strength": assist_strength,
        }
    )
    _atomic_json(run_dir / "manifest.json", manifest)
    print(
        "update={update} steps={steps} alive={alive:.2f}s distance={distance:.3f}m "
        "falls={falls} mean_speed={speed:.3f}m/s steps={alternating} crossings={crossings}".format(
            update=update,
            steps=model.num_timesteps,
            alive=metrics["longest_alive_seconds"],
            distance=metrics["best_distance"],
            falls=metrics["falls"],
            speed=metrics["mean_speed"],
            alternating=metrics["alternating_steps"],
            crossings=metrics["foot_crossings"],
        ),
        flush=True,
    )


def _curriculum_command(
    update: int, total_updates: int
) -> tuple[float, float, float, float]:
    if total_updates <= 1:
        return DEFAULT_WALK_SPEED, 1.0, 1.5, 0.0
    progress = update / total_updates
    if progress <= 0.15:
        return 0.0, 0.0, 0.0, 0.0
    if progress <= 0.45:
        blend = (progress - 0.15) / 0.30
        return DEFAULT_WALK_SPEED, 0.0, 3.0, 2.0 - 0.6 * blend
    if progress <= 0.70:
        blend = (progress - 0.45) / 0.25
        return DEFAULT_WALK_SPEED, blend, 3.0 - 1.5 * blend, 1.4 - 1.1 * blend
    if progress <= 0.85:
        blend = (progress - 0.70) / 0.15
        return DEFAULT_WALK_SPEED, 1.0, 1.5, 0.3 * (1.0 - blend)
    return DEFAULT_WALK_SPEED, 1.0, 1.5, 0.0


def train(args: argparse.Namespace) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"walk_{timestamp}"
    run_dir = PROJECT_ROOT / "runs" / run_id
    if run_dir.exists():
        raise FileExistsError(f"run already exists: {run_dir}")
    for name in ("checkpoints", "states", "recordings", "output", "tb"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    rollout_size = args.n_envs * args.n_steps
    total_updates = int(math.ceil(args.total_steps / rollout_size))
    actual_total_steps = total_updates * rollout_size
    batch_size = min(args.batch_size, rollout_size)
    if rollout_size % batch_size != 0:
        divisors = [value for value in range(batch_size, 1, -1) if rollout_size % value == 0]
        batch_size = divisors[0] if divisors else rollout_size

    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4) // max(1, args.n_envs // 2))))
    vec_env = _make_vec_env(args.n_envs, args.seed)
    if args.initialize_from is not None:
        model = PPO.load(
            args.initialize_from.resolve(),
            env=vec_env,
            device=args.device,
            tensorboard_log=str(run_dir / "tb"),
        )
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=batch_size,
            n_epochs=args.n_epochs,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            normalize_advantage=True,
            tensorboard_log=str(run_dir / "tb"),
            policy_kwargs={
                "net_arch": {"pi": [256, 256], "vf": [256, 256]},
                "activation_fn": torch.nn.Tanh,
            },
            verbose=0,
            seed=args.seed,
            device=args.device,
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "created_at": datetime.now().astimezone().isoformat(),
        "environment": "planar_humanoid_walk_v1",
        "actuated_dof": 8,
        "root_dof": 3,
        "algorithm": "PPO",
        "seed": args.seed,
        "probe_seed": args.probe_seed,
        "n_envs": args.n_envs,
        "n_steps": args.n_steps,
        "rollout_size": rollout_size,
        "requested_total_steps": args.total_steps,
        "actual_total_steps": actual_total_steps,
        "total_updates": total_updates,
        "initialized_from": (
            str(args.initialize_from.resolve()) if args.initialize_from is not None else None
        ),
        "fixed_target_speed": args.fixed_target_speed,
        "assist_start": args.assist_start,
        "assist_end": args.assist_end,
        "fixed_forward_reward_scale": args.forward_reward_scale,
        "fixed_gait_reward_scale": args.gait_reward_scale,
        "probe_seconds_per_update": args.probe_seconds,
        "updates": [],
    }

    try:
        initial_command = (
            (
                args.fixed_target_speed,
                args.forward_reward_scale,
                args.gait_reward_scale,
                args.assist_start,
            )
            if args.fixed_target_speed is not None
            else _curriculum_command(0, total_updates)
        )
        _record_update(
            model,
            run_dir,
            manifest,
            update=0,
            probe_seconds=args.probe_seconds,
            probe_seed=args.probe_seed,
            target_speed=initial_command[0],
            forward_reward_scale=initial_command[1],
            gait_reward_scale=initial_command[2],
            assist_strength=initial_command[3],
        )
        for update in range(1, total_updates + 1):
            fixed_assist = args.assist_start + (
                args.assist_end - args.assist_start
            ) * (update / total_updates)
            target_speed, forward_reward_scale, gait_reward_scale, assist_strength = (
                (
                    args.fixed_target_speed,
                    args.forward_reward_scale,
                    args.gait_reward_scale,
                    fixed_assist,
                )
                if args.fixed_target_speed is not None
                else _curriculum_command(update, total_updates)
            )
            vec_env.env_method("set_target_speed", target_speed)
            vec_env.env_method(
                "set_reward_scales", forward_reward_scale, gait_reward_scale
            )
            vec_env.env_method("set_assist_strength", assist_strength)
            model.learn(
                total_timesteps=rollout_size,
                reset_num_timesteps=False,
                tb_log_name="walk",
                progress_bar=False,
            )
            _record_update(
                model,
                run_dir,
                manifest,
                update=update,
                probe_seconds=args.probe_seconds,
                probe_seed=args.probe_seed,
                target_speed=target_speed,
                forward_reward_scale=forward_reward_scale,
                gait_reward_scale=gait_reward_scale,
                assist_strength=assist_strength,
            )
    finally:
        vec_env.close()

    if args.skip_render:
        return run_dir
    output = render_manifest_video(
        run_dir,
        width=args.width,
        height=args.height,
        fps=25,
    )
    print(f"video={output}", flush=True)
    return run_dir


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the planar humanoid and record every PPO policy update."
    )
    parser.add_argument("--render-only", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--total-steps", type=int, default=3_276_800)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.004)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--probe-seed", type=int, default=731)
    parser.add_argument("--probe-seconds", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--initialize-from", type=Path)
    parser.add_argument("--fixed-target-speed", type=float)
    parser.add_argument("--assist-start", type=float, default=0.0)
    parser.add_argument("--assist-end", type=float, default=0.0)
    parser.add_argument("--forward-reward-scale", type=float, default=1.0)
    parser.add_argument("--gait-reward-scale", type=float, default=1.5)
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args(argv)
    if args.total_steps <= 0 or args.n_envs <= 0 or args.n_steps <= 0:
        parser.error("total steps, n-envs and n-steps must be positive")
    if args.fixed_target_speed is not None and not 0.0 <= args.fixed_target_speed <= 1.10:
        parser.error("fixed target speed must be between 0 and 1.10")
    if not 0.0 <= args.assist_start <= 2.5 or not 0.0 <= args.assist_end <= 2.5:
        parser.error("assist strengths must be between 0 and 2.5")
    if not 0.0 <= args.forward_reward_scale <= 1.0:
        parser.error("forward reward scale must be between 0 and 1")
    if not 0.0 <= args.gait_reward_scale <= 4.0:
        parser.error("gait reward scale must be between 0 and 4")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.render_only is not None:
        output = render_manifest_video(
            args.render_only.resolve(),
            width=args.width,
            height=args.height,
            fps=25,
        )
        print(f"video={output}")
        return 0
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
