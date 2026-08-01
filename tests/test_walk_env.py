from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from walk_env import PlanarHumanoidEnv  # noqa: E402


def test_model_and_spaces_have_expected_dimensions() -> None:
    env = PlanarHumanoidEnv()
    try:
        assert env.model.nu == 8
        assert env.model.nq == 11
        assert env.model.nv == 11
        assert env.action_space.shape == (8,)
        assert env.observation_space.shape == (35,)
        np.testing.assert_allclose(env.model.actuator_ctrlrange[:, 0], -1.0)
        np.testing.assert_allclose(env.model.actuator_ctrlrange[:, 1], 1.0)
        assert env.control_dt == 0.04
    finally:
        env.close()


def test_reset_and_step_are_finite() -> None:
    env = PlanarHumanoidEnv()
    try:
        observation, info = env.reset(seed=7)
        assert observation.shape == (35,)
        assert np.isfinite(observation).all()
        assert info["torso_height"] > 0.9

        observation, reward, terminated, truncated, info = env.step(
            np.zeros(8, dtype=np.float32)
        )
        assert observation.shape == (35,)
        assert np.isfinite(observation).all()
        assert np.isfinite(reward)
        assert not truncated
        assert np.isfinite(info["forward_speed"])
        assert isinstance(terminated, bool)
    finally:
        env.close()


def test_reset_seed_is_deterministic() -> None:
    first = PlanarHumanoidEnv()
    second = PlanarHumanoidEnv()
    try:
        first_observation, _ = first.reset(seed=99)
        second_observation, _ = second.reset(seed=99)
        np.testing.assert_allclose(first_observation, second_observation)
    finally:
        first.close()
        second.close()


def test_low_torso_terminates_episode() -> None:
    env = PlanarHumanoidEnv()
    try:
        env.reset(seed=3)
        qpos, qvel = env.get_state()
        qpos[env._root_z_qpos_adr] = 0.35
        qpos[env._root_pitch_qpos_adr] = 1.45
        qvel.fill(0.0)
        env.set_state(qpos, qvel)
        _, _, terminated, _, _ = env.step(np.zeros(8, dtype=np.float32))
        assert terminated
    finally:
        env.close()


def test_target_speed_is_clamped_and_observed() -> None:
    env = PlanarHumanoidEnv()
    try:
        env.set_target_speed(5.0)
        observation, _ = env.reset(seed=5)
        assert env.target_speed == 1.10
        assert observation[-11] == 1.0
        assert observation[-10] == 0.0
        assert observation[-9] == 1.0
        env.set_reward_scales(-1.0, 99.0)
        assert env.forward_reward_scale == 0.0
        assert env.gait_reward_scale == 4.0
        env.set_assist_strength(99.0)
        assert env.assist_strength == 2.5
    finally:
        env.close()


def test_gait_targets_alternate_swing_foot_and_stride_direction() -> None:
    env = PlanarHumanoidEnv(target_speed=0.8)
    try:
        env.elapsed_steps = 0
        start_x, start_z, start_contacts = env._gait_targets()
        assert start_x[0] < 0.0 < start_x[1]
        np.testing.assert_array_equal(start_contacts, [1.0, 1.0])

        env.elapsed_steps = 6
        left_mid_x, left_mid_z, left_mid_contacts = env._gait_targets()
        assert left_mid_z[0] > left_mid_z[1]
        np.testing.assert_array_equal(left_mid_contacts, [0.0, 1.0])

        env.elapsed_steps = 17
        right_mid_x, right_mid_z, right_mid_contacts = env._gait_targets()
        assert right_mid_z[1] > right_mid_z[0]
        np.testing.assert_array_equal(right_mid_contacts, [1.0, 0.0])
        assert left_mid_x[0] > start_x[0]
        assert right_mid_x[1] > left_mid_x[1]
    finally:
        env.close()


def test_walking_episode_times_out_without_foot_exchange() -> None:
    env = PlanarHumanoidEnv(target_speed=0.8, gait_reward_scale=3.0)
    try:
        env.reset(seed=11)
        fixed_qpos, fixed_qvel = env.get_state()
        fixed_qvel.fill(0.0)
        info = {}
        terminated = False
        for _ in range(int(round(1.40 / env.control_dt))):
            env.set_state(fixed_qpos, fixed_qvel)
            _, _, terminated, _, info = env.step(np.zeros(8, dtype=np.float32))
            if terminated:
                break
        assert terminated
        assert info["gait_timeout"]
        assert not info["fallen"]
    finally:
        env.close()


def test_replay_can_disable_training_gait_timeout() -> None:
    env = PlanarHumanoidEnv(
        target_speed=0.8,
        gait_reward_scale=3.0,
        gait_timeout_seconds=None,
    )
    try:
        env.reset(seed=11)
        fixed_qpos, fixed_qvel = env.get_state()
        fixed_qvel.fill(0.0)
        info = {}
        for _ in range(int(round(2.0 / env.control_dt))):
            env.set_state(fixed_qpos, fixed_qvel)
            _, _, terminated, _, info = env.step(np.zeros(8, dtype=np.float32))
            assert not terminated
        assert not info["gait_timeout"]
    finally:
        env.close()


def test_goal_marker_is_hidden_without_moving_scene_bounds() -> None:
    env = PlanarHumanoidEnv()
    try:
        goal_id = env._goal_line_geom_id
        env.set_goal_marker(None)
        assert env.model.geom_pos[goal_id, 0] == 0.0
        assert env.model.geom_rgba[goal_id, 3] == 0.0
        env.set_goal_marker(10.0)
        assert env.model.geom_pos[goal_id, 0] == 10.0
        assert env.model.geom_rgba[goal_id, 3] == 1.0
    finally:
        env.close()


def test_gait_assistance_is_finite_and_phase_dependent() -> None:
    env = PlanarHumanoidEnv(target_speed=0.8, assist_strength=1.0)
    try:
        env.reset(seed=13)
        env.elapsed_steps = 0
        first = env._gait_assist_action()
        env.elapsed_steps = 11
        second = env._gait_assist_action()
        assert first.shape == (8,)
        assert np.isfinite(first).all()
        assert np.isfinite(second).all()
        assert not np.allclose(first, second)
    finally:
        env.close()
