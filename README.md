# AI Learns to Walk from Scratch

An independent MuJoCo and PPO experiment in which a 3D humanoid learns planar locomotion. The policy controls eight actuated joints: the left and right shoulders, hips, knees, and ankles. The root has three passive degrees of freedom for horizontal motion, vertical motion, and planar pitch.

The main reward follows a conventional locomotion structure: an alive reward plus measured forward velocity, minus control cost. Foot separation, world-space foot height, contact rhythm, and stance stability are auxiliary signals. The observation also includes a sine/cosine phase clock with a 0.90-second period.

Training starts with standing, introduces phase-based PD assistance to expose the policy to alternating steps, and then continuously decays that assistance to zero. Every update records its assistance strength in the manifest. Final acceptance requires `assist_strength=0`, so the completed motion is produced by the PPO policy rather than a scripted joint animation.

Continuation training supports `--fixed-target-speed`, `--forward-reward-scale`, `--gait-reward-scale`, and `--assist-start/--assist-end` for separately tuning balance, propulsion, gait, and assistance removal. These values are recorded in the manifest.

## Video Method

Multiple physics environments run in parallel during training. After each PPO policy update, the system evaluates that policy with the same test seed and stores a complete state trajectory. The final training-process video orders these evaluations chronologically; failed policies are retained rather than replaced with selected successful clips.

The video therefore shows the complete evaluation attempt for each displayed policy version, not every physics step from every parallel training environment. `manifest.json` records training steps, checkpoint hashes, evaluation metrics, and state-trajectory paths for traceability.

The complete-attempt edit follows these rules:

- A normal walking policy ends at the natural action boundary after 30 valid alternating steps; distance is not an end condition.
- An unsuccessful policy remains visible until the humanoid fully falls and settles, or reaches a five-second gait/progress deadlock.
- The final policy uses a visible 10-meter finish line as the challenge endpoint.
- A 120-second limit is only an internal guard against a stuck simulation. Triggering it blocks output rather than becoming a video ending.
- Adjacent policies use a visual dissolve with no black transition frames.

## Setup

```powershell
cd <project-directory>
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The PPO MLP is small and the main bottleneck is parallel MuJoCo simulation on the CPU, so CPU PyTorch is used by default.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run a short smoke training session or a full training session:

```powershell
.\.venv\Scripts\python.exe src\train_and_record.py --run-id smoke --total-steps 16384 --n-envs 2 --n-steps 256 --probe-seconds 2
.\.venv\Scripts\python.exe src\train_and_record.py --run-id full
```

Render an existing run without retraining:

```powershell
.\.venv\Scripts\python.exe src\train_and_record.py --render-only runs\full
```

Replay every checkpoint as one complete attempt with at most two workers:

```powershell
.\.venv\Scripts\python.exe src\replay_single_attempts.py runs\full_learning_process `
  --run-id full_learning_process_complete_attempt_v3 --workers 2
```

The final video is written to:

```text
runs\<run-id>\output\humanoid_learns_to_walk_full.mp4
```

Output is 1280x720 at 25 fps, with no narration or music. It contains only the simulation, training progress, and objective evaluation metrics.
