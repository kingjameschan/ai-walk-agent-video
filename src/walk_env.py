from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML_PATH = PROJECT_ROOT / "assets" / "humanoid_walk.xml"


class PlanarHumanoidEnv(gym.Env[np.ndarray, np.ndarray]):
    """A compact 3D-rendered humanoid constrained to sagittal-plane motion."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    CONTROLLED_JOINTS = (
        "left_shoulder",
        "right_shoulder",
        "left_hip",
        "left_knee",
        "left_ankle",
        "right_hip",
        "right_knee",
        "right_ankle",
    )

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_XML_PATH,
        max_episode_steps: int = 500,
        render_width: int = 1280,
        render_height: int = 720,
        target_speed: float = 0.0,
        forward_reward_scale: float = 1.0,
        gait_reward_scale: float = 1.0,
        assist_strength: float = 0.0,
        gait_timeout_seconds: float | None = 1.40,
    ) -> None:
        super().__init__()
        self.xml_path = Path(xml_path).resolve()
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = 10
        self.control_dt = float(self.model.opt.timestep * self.frame_skip)
        self.max_episode_steps = int(max_episode_steps)
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.elapsed_steps = 0
        self.target_speed = float(target_speed)
        self.forward_reward_scale = float(forward_reward_scale)
        self.gait_reward_scale = float(gait_reward_scale)
        self.assist_strength = float(assist_strength)
        self.gait_timeout_seconds = gait_timeout_seconds
        self._renderer: mujoco.Renderer | None = None
        self._camera: mujoco.MjvCamera | None = None

        if self.model.nu != 8:
            raise ValueError(f"expected 8 actuators, got {self.model.nu}")

        self.action_space = spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(35,), dtype=np.float32
        )

        self._joint_qpos_adrs = np.asarray(
            [self.model.jnt_qposadr[self._joint_id(name)] for name in self.CONTROLLED_JOINTS],
            dtype=np.int32,
        )
        self._joint_dof_adrs = np.asarray(
            [self.model.jnt_dofadr[self._joint_id(name)] for name in self.CONTROLLED_JOINTS],
            dtype=np.int32,
        )
        self._root_x_qpos_adr = int(self.model.jnt_qposadr[self._joint_id("root_x")])
        self._root_z_qpos_adr = int(self.model.jnt_qposadr[self._joint_id("root_z")])
        self._root_pitch_qpos_adr = int(
            self.model.jnt_qposadr[self._joint_id("root_pitch")]
        )
        self._root_x_dof_adr = int(self.model.jnt_dofadr[self._joint_id("root_x")])
        self._torso_id = self._body_id("torso")
        self._floor_geom_id = self._geom_id("floor")
        self._goal_line_geom_id = self._geom_id("goal_line")
        self._left_foot_geom_id = self._geom_id("left_foot_geom")
        self._right_foot_geom_id = self._geom_id("right_foot_geom")
        self._left_foot_body_id = self._body_id("left_foot")
        self._right_foot_body_id = self._body_id("right_foot")

        self._neutral_targets = np.asarray(
            [0.0, 0.0, 0.0, 0.08, -0.04, 0.0, 0.08, -0.04],
            dtype=np.float64,
        )
        self._previous_action = np.zeros(8, dtype=np.float64)
        self._last_contacts = (1.0, 1.0)
        self._air_steps = np.zeros(2, dtype=np.int32)
        self._last_landed_foot: int | None = None
        self._previous_foot_x = np.zeros(2, dtype=np.float64)
        self._last_foot_order = 0
        self._steps_since_crossing = 0

    def _joint_id(self, name: str) -> int:
        value = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if value < 0:
            raise KeyError(f"joint not found: {name}")
        return int(value)

    def _body_id(self, name: str) -> int:
        value = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if value < 0:
            raise KeyError(f"body not found: {name}")
        return int(value)

    def _geom_id(self, name: str) -> int:
        value = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if value < 0:
            raise KeyError(f"geom not found: {name}")
        return int(value)

    @property
    def torso_height(self) -> float:
        return float(self.data.xpos[self._torso_id, 2])

    @property
    def torso_pitch(self) -> float:
        raw = float(self.data.qpos[self._root_pitch_qpos_adr])
        return float(np.arctan2(np.sin(raw), np.cos(raw)))

    def _foot_contacts(self) -> tuple[float, float]:
        left = 0.0
        right = 0.0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            pair = {int(contact.geom1), int(contact.geom2)}
            if self._floor_geom_id not in pair:
                continue
            if self._left_foot_geom_id in pair:
                left = 1.0
            if self._right_foot_geom_id in pair:
                right = 1.0
        return left, right

    def _foot_positions(self) -> np.ndarray:
        return np.asarray(
            [
                self.data.xpos[self._left_foot_body_id].copy(),
                self.data.xpos[self._right_foot_body_id].copy(),
            ]
        )

    def _get_obs(self) -> np.ndarray:
        pitch = self.torso_pitch
        phase_sin, phase_cos = self._phase_features()
        joint_positions = self.data.qpos[self._joint_qpos_adrs] / np.pi
        velocities = np.clip(self.data.qvel / 12.0, -3.0, 3.0)
        contacts = np.asarray(self._foot_contacts(), dtype=np.float64)
        observation = np.concatenate(
            (
                np.asarray([self.torso_height / 1.18, np.sin(pitch), np.cos(pitch)]),
                joint_positions,
                velocities,
                contacts,
                np.asarray([self.target_speed / 1.10, phase_sin, phase_cos]),
                self._previous_action,
            )
        )
        return observation.astype(np.float32, copy=False)

    def set_target_speed(self, target_speed: float) -> None:
        self.target_speed = float(np.clip(target_speed, 0.0, 1.10))

    def set_reward_scales(
        self, forward_reward_scale: float, gait_reward_scale: float
    ) -> None:
        self.forward_reward_scale = float(np.clip(forward_reward_scale, 0.0, 1.0))
        self.gait_reward_scale = float(np.clip(gait_reward_scale, 0.0, 4.0))

    def set_assist_strength(self, assist_strength: float) -> None:
        self.assist_strength = float(np.clip(assist_strength, 0.0, 2.5))

    def set_goal_marker(self, distance: float | None) -> None:
        self.model.geom_pos[self._goal_line_geom_id, 0] = (
            0.0 if distance is None else float(distance)
        )
        self.model.geom_rgba[self._goal_line_geom_id, 3] = (
            0.0 if distance is None else 1.0
        )
        mujoco.mj_forward(self.model, self.data)

    def _gait_assist_action(self) -> np.ndarray:
        if self.target_speed <= 0.02 or self.assist_strength <= 0.0:
            return np.zeros(8, dtype=np.float64)
        phase_angle = 2.0 * np.pi * self._gait_phase()
        phase_cos = float(np.cos(phase_angle))
        phase_sin = float(np.sin(phase_angle))
        hips = np.asarray([0.38 * phase_cos, -0.38 * phase_cos])
        knees = np.asarray(
            [
                0.10 + 0.48 * max(0.0, phase_sin),
                0.10 + 0.48 * max(0.0, -phase_sin),
            ]
        )
        ankles = np.clip(-0.80 * (hips + knees), -0.70, 0.70)
        targets = np.asarray(
            [
                -0.40 * phase_cos,
                0.40 * phase_cos,
                hips[0],
                knees[0],
                ankles[0],
                hips[1],
                knees[1],
                ankles[1],
            ]
        )
        positions = self.data.qpos[self._joint_qpos_adrs]
        velocities = self.data.qvel[self._joint_dof_adrs]
        proportional = np.asarray([1.5, 1.5, 3.0, 2.4, 2.0, 3.0, 2.4, 2.0])
        derivative = np.asarray([0.08, 0.08, 0.14, 0.10, 0.08, 0.14, 0.10, 0.08])
        return np.clip(
            proportional * (targets - positions) - derivative * velocities,
            -1.0,
            1.0,
        )

    def _phase_features(self) -> tuple[float, float]:
        if self.target_speed <= 0.02:
            return 0.0, 1.0
        phase = 2.0 * np.pi * self._gait_phase()
        return float(np.sin(phase)), float(np.cos(phase))

    def _gait_phase(self) -> float:
        if self.target_speed <= 0.02:
            return 0.0
        gait_period_seconds = 0.90
        return float(
            ((self.elapsed_steps * self.control_dt) / gait_period_seconds) % 1.0
        )

    def _gait_targets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        locomotion_gate = float(np.clip(self.target_speed / 0.80, 0.0, 1.0))
        phase = self._gait_phase()
        phase_angle = 2.0 * np.pi * phase
        if phase < 0.5:
            left_stride = -1.0 + 4.0 * phase
        else:
            left_stride = 3.0 - 4.0 * phase

        stride_amplitude = 0.18 * locomotion_gate
        desired_relative_x = stride_amplitude * np.asarray(
            [left_stride, -left_stride], dtype=np.float64
        )
        lift_amplitude = 0.14 * locomotion_gate
        desired_world_z = np.asarray(
            [
                0.082 + lift_amplitude * max(0.0, float(np.sin(phase_angle))),
                0.082 + lift_amplitude * max(0.0, float(-np.sin(phase_angle))),
            ],
            dtype=np.float64,
        )
        desired_contacts = np.ones(2, dtype=np.float64)
        phase_sin = float(np.sin(phase_angle))
        if phase_sin > 0.18:
            desired_contacts[0] = 0.0
        elif phase_sin < -0.18:
            desired_contacts[1] = 0.0
        return desired_relative_x, desired_world_z, desired_contacts

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        del options
        mujoco.mj_resetData(self.model, self.data)
        self.elapsed_steps = 0
        self._previous_action.fill(0.0)

        self.data.qpos[self._root_x_qpos_adr] = 0.0
        self.data.qpos[self._root_z_qpos_adr] = 0.0
        self.data.qpos[self._root_pitch_qpos_adr] = self.np_random.uniform(-0.045, 0.045)
        locomotion_gate = float(np.clip(self.target_speed / 0.80, 0.0, 1.0))
        initial_gait_pose = np.asarray(
            [-0.18, 0.18, 0.18, 0.12, -0.10, -0.18, 0.12, 0.10],
            dtype=np.float64,
        )
        joint_noise = self.np_random.uniform(-0.035, 0.035, size=8)
        self.data.qpos[self._joint_qpos_adrs] = (
            self._neutral_targets * (1.0 - locomotion_gate)
            + initial_gait_pose * locomotion_gate
            + joint_noise
        )
        self.data.qvel[:] = self.np_random.normal(0.0, 0.025, size=self.model.nv)
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._last_contacts = self._foot_contacts()
        self._air_steps.fill(0)
        self._last_landed_foot = None
        self._previous_foot_x = self._foot_positions()[:, 0]
        initial_delta = float(self._previous_foot_x[0] - self._previous_foot_x[1])
        self._last_foot_order = 1 if initial_delta > 0.04 else -1 if initial_delta < -0.04 else 0
        self._steps_since_crossing = 0
        return self._get_obs(), self._info(0.0, 0.0, 0.0, False)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (8,):
            raise ValueError(f"expected action shape (8,), got {action.shape}")
        action = np.clip(action, -1.0, 1.0)
        assisted_action = np.clip(
            action + self.assist_strength * self._gait_assist_action(), -1.0, 1.0
        )
        previous_action = self._previous_action.copy()
        self._previous_action = 0.35 * previous_action + 0.65 * assisted_action
        self.data.ctrl[:] = self._previous_action

        old_x = float(self.data.qpos[self._root_x_qpos_adr])
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self.elapsed_steps += 1

        new_x = float(self.data.qpos[self._root_x_qpos_adr])
        forward_speed = (new_x - old_x) / self.control_dt
        pitch = self.torso_pitch
        height = self.torso_height
        upright = max(0.0, float(np.cos(pitch)))
        height_score = float(np.clip((height - 0.56) / 0.62, 0.0, 1.0))
        healthy = height > 0.78 and abs(pitch) < 1.00

        contacts = np.asarray(self._foot_contacts(), dtype=np.float64)
        foot_positions = self._foot_positions()
        foot_x_speed = (foot_positions[:, 0] - self._previous_foot_x) / self.control_dt
        foot_slip = float(np.square(np.clip(foot_x_speed, -3.0, 3.0)) @ contacts)
        swing_progress = float(
            np.sum(
                np.clip(foot_x_speed, 0.0, 2.0)
                * (1.0 - contacts)
                * np.clip((foot_positions[:, 2] - 0.04) / 0.15, 0.0, 1.0)
            )
        )
        alternating_step = False
        for foot_index in range(2):
            if contacts[foot_index] < 0.5:
                self._air_steps[foot_index] += 1
                continue
            newly_landed = self._last_contacts[foot_index] < 0.5
            if newly_landed:
                other = 1 - foot_index
                landed_ahead = foot_positions[foot_index, 0] > foot_positions[other, 0] + 0.04
                enough_air_time = self._air_steps[foot_index] * self.control_dt >= 0.12
                alternates = (
                    self._last_landed_foot is None
                    or self._last_landed_foot != foot_index
                )
                if landed_ahead and enough_air_time and alternates:
                    alternating_step = True
                    self._last_landed_foot = foot_index
                self._air_steps[foot_index] = 0
        self._last_contacts = (float(contacts[0]), float(contacts[1]))
        self._previous_foot_x = foot_positions[:, 0].copy()

        stride_width = abs(float(foot_positions[0, 0] - foot_positions[1, 0]))
        overstride = max(0.0, stride_width - 0.50)
        foot_delta = float(foot_positions[0, 0] - foot_positions[1, 0])
        foot_order = 1 if foot_delta > 0.04 else -1 if foot_delta < -0.04 else 0
        foot_crossing = (
            foot_order != 0
            and self._last_foot_order != 0
            and foot_order != self._last_foot_order
        )
        if foot_order != 0:
            self._last_foot_order = foot_order
        if self.target_speed > 0.02 and self.gait_reward_scale > 0.0:
            self._steps_since_crossing = (
                0 if foot_crossing else self._steps_since_crossing + 1
            )
        else:
            self._steps_since_crossing = 0
        locomotion_gate = float(np.clip(self.target_speed / 0.80, 0.0, 1.0))
        desired_relative_x, desired_world_z, desired_contacts = self._gait_targets()
        contact_timing = 1.0 - 0.5 * float(np.abs(contacts - desired_contacts).sum())
        contact_timing = float(np.clip(contact_timing, 0.0, 1.0))
        desired_swing = 1.0 - desired_contacts
        swing_clearance = float(
            np.sum(
                desired_swing
                * np.clip((foot_positions[:, 2] - 0.055) / 0.10, 0.0, 1.0)
            )
        )
        torso_position = self.data.xpos[self._torso_id]
        foot_relative_x = foot_positions[:, 0] - torso_position[0]
        foot_x_tracking = float(
            np.mean(np.exp(-0.5 * np.square((foot_relative_x - desired_relative_x) / 0.16)))
        )
        foot_z_tracking = float(
            np.mean(np.exp(-0.5 * np.square((foot_positions[:, 2] - desired_world_z) / 0.075)))
        )
        foot_target_tracking = 0.55 * foot_x_tracking + 0.45 * foot_z_tracking
        desired_foot_delta = float(desired_relative_x[0] - desired_relative_x[1])
        foot_order_tracking = float(
            np.exp(-0.5 * ((foot_delta - desired_foot_delta) / 0.20) ** 2)
        )
        desired_foot_speed = 2.0 * self.target_speed * (1.0 - desired_contacts)
        foot_velocity_tracking = float(
            np.mean(
                np.exp(
                    -0.5 * np.square((foot_x_speed - desired_foot_speed) / 0.42)
                )
            )
        )
        stance_count = max(1.0, float(desired_contacts.sum()))
        stance_stability = float(
            np.sum(
                desired_contacts
                * contacts
                * np.exp(-0.5 * np.square(foot_x_speed / 0.28))
            )
            / stance_count
        )

        speed_tracking = float(
            np.exp(-0.5 * ((forward_speed - self.target_speed) / 0.35) ** 2)
        )
        posture_gate = upright * height_score
        forward_progress = float(np.clip(forward_speed, -0.50, 1.40))
        height_tracking = float(np.exp(-0.5 * ((height - 1.15) / 0.16) ** 2))
        control_cost = 0.002 * float(np.square(self._previous_action).sum())
        smoothness_cost = 0.004 * float(
            np.square(self._previous_action - previous_action).sum()
        )
        joint_speed_cost = 0.0002 * float(np.square(self.data.qvel[3:]).sum())
        gait_reward = self.gait_reward_scale * locomotion_gate * (
            0.70 * float(alternating_step)
            + 0.35 * float(foot_crossing)
            + 0.04 * swing_progress
            + 0.16 * contact_timing
            + 0.05 * swing_clearance
            + 1.20 * foot_target_tracking
            + 0.65 * foot_order_tracking
            + 0.40 * foot_velocity_tracking
            + 0.18 * stance_stability
        )
        forward_reward = self.forward_reward_scale * locomotion_gate * (
            1.20 * forward_progress + 0.45 * speed_tracking * posture_gate
        )
        reward = (
            1.00 * float(healthy)
            + 0.15 * upright
            + 0.10 * height_score
            + 0.15 * height_tracking
            + forward_reward
            + gait_reward
            - control_cost
            - smoothness_cost
            - joint_speed_cost
            - 0.010 * foot_slip
            - 2.00 * overstride**2
            - 0.10 * pitch**2
        )

        gait_timeout = False
        if self.gait_timeout_seconds is not None:
            gait_timeout_steps = int(round(self.gait_timeout_seconds / self.control_dt))
            gait_timeout = self._steps_since_crossing >= gait_timeout_steps
        terminated = not healthy or gait_timeout
        if terminated:
            reward -= 10.0
        truncated = self.elapsed_steps >= self.max_episode_steps
        info = self._info(
            forward_speed,
            speed_tracking,
            reward,
            not healthy,
            alternating_step=alternating_step,
            foot_slip=foot_slip,
            stride_width=stride_width,
            contact_timing=contact_timing,
            foot_target_tracking=foot_target_tracking,
            foot_velocity_tracking=foot_velocity_tracking,
            stance_stability=stance_stability,
            foot_crossing=foot_crossing,
            foot_order_tracking=foot_order_tracking,
            gait_timeout=gait_timeout,
        )
        return self._get_obs(), float(reward), terminated, truncated, info

    def _info(
        self,
        forward_speed: float,
        speed_tracking: float,
        reward: float,
        fallen: bool,
        alternating_step: bool = False,
        foot_slip: float = 0.0,
        stride_width: float = 0.0,
        contact_timing: float = 0.0,
        foot_target_tracking: float = 0.0,
        foot_velocity_tracking: float = 0.0,
        stance_stability: float = 0.0,
        foot_crossing: bool = False,
        foot_order_tracking: float = 0.0,
        gait_timeout: bool = False,
    ) -> dict[str, Any]:
        left_contact, right_contact = self._foot_contacts()
        return {
            "x_position": float(self.data.qpos[self._root_x_qpos_adr]),
            "forward_speed": float(forward_speed),
            "torso_height": self.torso_height,
            "torso_pitch": self.torso_pitch,
            "speed_tracking": float(speed_tracking),
            "target_speed": self.target_speed,
            "forward_reward_scale": self.forward_reward_scale,
            "gait_reward_scale": self.gait_reward_scale,
            "assist_strength": self.assist_strength,
            "reward": float(reward),
            "fallen": bool(fallen),
            "left_foot_contact": left_contact,
            "right_foot_contact": right_contact,
            "alternating_step": bool(alternating_step),
            "foot_slip": float(foot_slip),
            "stride_width": float(stride_width),
            "contact_timing": float(contact_timing),
            "foot_target_tracking": float(foot_target_tracking),
            "foot_velocity_tracking": float(foot_velocity_tracking),
            "stance_stability": float(stance_stability),
            "foot_crossing": bool(foot_crossing),
            "foot_order_tracking": float(foot_order_tracking),
            "gait_timeout": bool(gait_timeout),
        }

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.data.qpos.copy(), self.data.qvel.copy()

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        qpos = np.asarray(qpos, dtype=np.float64)
        qvel = np.asarray(qvel, dtype=np.float64)
        if qpos.shape != (self.model.nq,) or qvel.shape != (self.model.nv,):
            raise ValueError(
                f"state shape mismatch: qpos={qpos.shape}, qvel={qvel.shape}"
            )
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    def render(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
            self._camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(self._camera)
            self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._camera.azimuth = 102.0
            self._camera.elevation = -9.0
            self._camera.distance = 3.35

        assert self._camera is not None
        self._camera.lookat[:] = (
            float(self.data.xpos[self._torso_id, 0]) + 0.55,
            0.0,
            0.78,
        )
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._camera = None
