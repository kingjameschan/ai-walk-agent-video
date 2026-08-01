from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from walk_env import PlanarHumanoidEnv


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    )
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _compact_timesteps(timesteps: int) -> str:
    if timesteps >= 1_000_000:
        return f"{timesteps / 1_000_000:.2f}M steps"
    if timesteps >= 1_000:
        return f"{timesteps / 1_000:.1f}K steps"
    return f"{timesteps:,} steps"


def _hud_lines(
    entry: dict[str, Any], entry_index: int, entry_count: int
) -> tuple[str, str, str, str]:
    metrics = entry["metrics"]
    progress = f"Policy {entry_index + 1} / {entry_count}"
    training = (
        f"Training {_compact_timesteps(int(entry['timesteps']))}  |  "
        f"Target {entry['target_speed']:.2f} m/s  |  "
        f"Assist {entry.get('assist_strength', 0.0):.2f}"
    )
    if metrics.get("goal_distance") is not None:
        training += f"  |  Finish {float(metrics['goal_distance']):.0f} m"
    performance = (
        f"Upright {metrics['longest_alive_seconds']:.1f} s  |  "
        f"Distance {metrics['best_distance']:.2f} m  |  "
        f"Alternating steps {metrics.get('alternating_steps', 0)}  |  "
        f"Falls {metrics['falls']}"
    )
    return "AI Learns to Walk", progress, training, performance


class RawVideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: int) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg was not found on PATH")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.width = width
        self.height = height
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3):
            raise ValueError(f"unexpected frame shape: {frame.shape}")
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if self._process.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")
        self._process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        if self._process.stdin is not None:
            self._process.stdin.close()
        stderr = b""
        if self._process.stderr is not None:
            stderr = self._process.stderr.read()
        return_code = self._process.wait()
        if return_code != 0:
            raise RuntimeError(
                f"ffmpeg failed for {self.path}: {stderr.decode('utf-8', errors='replace')}"
            )

    def __enter__(self) -> "RawVideoWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            if self._process.stdin is not None:
                self._process.stdin.close()
            self._process.kill()
            self._process.wait()


def _overlay(
    frame: np.ndarray,
    entry: dict[str, Any],
    entry_index: int,
    entry_count: int,
    output_height: int,
    frame_index: int = 0,
    frame_count: int = 1,
) -> np.ndarray:
    scene = Image.fromarray(frame).convert("RGBA")
    width, scene_height = scene.size
    header_height = output_height - scene_height
    if header_height <= 0:
        raise ValueError("output height must leave room for the information header")

    image = Image.new("RGBA", (width, output_height), (18, 22, 26, 255))
    image.paste(scene, (0, header_height))
    draw = ImageDraw.Draw(image)
    scale = min(width / 1280.0, output_height / 720.0)
    title_font = _font(max(15, round(26 * scale)))
    body_font = _font(max(11, round(18 * scale)))
    small_font = _font(max(10, round(16 * scale)))
    margin = max(14, round(28 * scale))

    title, progress, line1, line2 = _hud_lines(entry, entry_index, entry_count)
    draw.text(
        (margin, max(7, round(10 * scale))),
        title,
        font=title_font,
        fill=(245, 248, 250, 255),
    )
    metrics = entry["metrics"]
    line1_y = max(39, round(45 * scale))
    line2_y = max(61, round(72 * scale))
    draw.text((margin, line1_y), line1, font=body_font, fill=(190, 207, 216, 255))
    draw.text((margin, line2_y), line2, font=small_font, fill=(105, 199, 220, 255))

    right_text = progress
    right_color = (162, 177, 186, 255)
    outcome = str(metrics.get("outcome") or "")
    hold_frames = int(metrics.get("hold_frames") or 0)
    if outcome and hold_frames > 0 and frame_index >= max(0, frame_count - hold_frames):
        outcome_labels = {
            "success": "Goal reached",
            "fall": "Full fall",
            "deadlock": "Unable to continue",
        }
        outcome_colors = {
            "success": (107, 211, 157, 255),
            "fall": (236, 155, 105, 255),
            "deadlock": (226, 190, 100, 255),
        }
        right_text = f"Result: {outcome_labels.get(outcome, outcome)}"
        right_color = outcome_colors.get(outcome, right_color)
    right_box = draw.textbbox((0, 0), right_text, font=small_font)
    right_width = right_box[2] - right_box[0]
    draw.text(
        (width - right_width - margin, max(10, round(16 * scale))),
        right_text,
        font=small_font,
        fill=right_color,
    )

    bar_x0 = margin
    bar_x1 = width - margin
    bar_y0 = header_height - max(8, round(10 * scale))
    bar_y1 = header_height - max(3, round(4 * scale))
    draw.rounded_rectangle((bar_x0, bar_y0, bar_x1, bar_y1), radius=3, fill=(42, 49, 54, 255))
    fraction = (entry_index + 1) / max(1, entry_count)
    draw.rounded_rectangle(
        (bar_x0, bar_y0, bar_x0 + (bar_x1 - bar_x0) * fraction, bar_y1),
        radius=3,
        fill=(42, 177, 205, 255),
    )

    return np.asarray(image.convert("RGB"))


def _blend_frames(first: np.ndarray, second: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return np.rint(
        first.astype(np.float32) * (1.0 - alpha)
        + second.astype(np.float32) * alpha
    ).astype(np.uint8)


def _goal_distance(entry: dict[str, Any]) -> float | None:
    value = entry.get("metrics", {}).get("goal_distance")
    return None if value is None else float(value)


def _concat_segments(segment_paths: list[Path], output_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg was not found on PATH")
    concat_file = output_path.parent / "segments.txt"
    concat_file.write_text(
        "".join(f"file '{path.resolve().as_posix()}'\n" for path in segment_paths),
        encoding="utf-8",
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def probe_video(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe was not found on PATH")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(result.stdout)


def render_manifest_video(
    run_dir: Path,
    width: int = 1280,
    height: int = 720,
    fps: int = 25,
    transition_seconds: float = 0.24,
) -> Path:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["updates"]
    if not entries:
        raise RuntimeError("manifest has no policy updates")

    segments_dir = run_dir / "recordings"
    output_dir = run_dir / "output"
    segments_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    header_height = max(84, round(height * 0.16))
    scene_height = height - header_height
    env = PlanarHumanoidEnv(render_width=width, render_height=scene_height)
    segment_paths: list[Path] = []
    transition_frames = max(0, int(round(transition_seconds * fps)))
    try:
        for index, entry in enumerate(entries):
            segment_path = segments_dir / f"update_{int(entry['update']):04d}.mp4"
            segment_paths.append(segment_path)
            if segment_path.exists() and segment_path.stat().st_size > 0:
                continue
            state_path = run_dir / entry["state_file"]
            with np.load(state_path) as trajectory:
                qpos = trajectory["qpos"]
                qvel = trajectory["qvel"]
                with RawVideoWriter(segment_path, width, height, fps) as writer:
                    env.set_goal_marker(_goal_distance(entry))
                    last_composed: np.ndarray | None = None
                    for frame_index in range(qpos.shape[0]):
                        env.set_state(qpos[frame_index], qvel[frame_index])
                        frame = env.render()
                        composed = _overlay(
                            frame,
                            entry,
                            index,
                            len(entries),
                            output_height=height,
                            frame_index=frame_index,
                            frame_count=qpos.shape[0],
                        )
                        writer.write(composed)
                        last_composed = composed
                    if index + 1 < len(entries) and transition_frames > 0:
                        next_entry = entries[index + 1]
                        next_state_path = run_dir / next_entry["state_file"]
                        with np.load(next_state_path) as next_trajectory:
                            env.set_goal_marker(_goal_distance(next_entry))
                            env.set_state(next_trajectory["qpos"][0], next_trajectory["qvel"][0])
                            next_composed = _overlay(
                                env.render(),
                                next_entry,
                                index + 1,
                                len(entries),
                                output_height=height,
                                frame_index=0,
                                frame_count=next_trajectory["qpos"].shape[0],
                            )
                        if last_composed is None:
                            raise RuntimeError(f"empty trajectory: {state_path}")
                        for transition_index in range(transition_frames):
                            writer.write(
                                _blend_frames(
                                    last_composed,
                                    next_composed,
                                    (transition_index + 1) / (transition_frames + 1),
                                )
                            )
            print(
                f"rendered update={entry['update']} segment={segment_path.name}",
                flush=True,
            )
    finally:
        env.close()

    output_path = output_dir / manifest.get(
        "output_filename", "humanoid_learns_to_walk_full.mp4"
    )
    _concat_segments(segment_paths, output_path)
    metadata = probe_video(output_path)
    (output_dir / "video_probe.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output_path
