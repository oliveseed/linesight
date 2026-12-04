# Linesight — Agent Guide

BeamNG autonomous racing using reinforcement learning.

## About

The project trains a IQN (Implicit Quantile Network) to complete a 21 km racetrack (nord) in BeamNG. It is adapted from a project originally built for Trackmania, and inherits most of its architecture and hyperparameters. Maintaining compatibility with Trackmania is not required; however, the project contains remnants of the Trackmania implementation that have not yet been cleaned up.

The adaptation is currently functional but unoptimized. While no reward hacking is detected, there are some important issues that have not been properly addressed yet:
- The configuration is tuned on Trackmania's deterministic physics, but BeamNG is nondeterminisitc.
- The configuration is tuned for a 1-minute long racetrack, but nord takes 8-9 minutes to complete.
- The policy must be visionless. Vision is available in BeamNG but only for debugging/experimentation.
- The map cycle functionality is leftover and not currently being used.

The Python side (this project repo) communicates with an external Lua interface located at `C:\Users\ouasd\AppData\Local\BeamNG\BeamNG.tech\current\mods\unpacked\extractdata\lua\vehicle\extensions\vehicleEngineCode.lua`. Do not modify this Lua script directly but feel free to read it and suggest to the user if there is a strong reason to modify it.

## Quick Start

Run python in the project's virtual environment which already has all requirements installed. If you cannot find it or are unable to activate it, abort. Do not install requirements outside the project's environment.

## Running

| What | Command | Notes |
|------|---------|-------|
| Training | `python scripts/train.py` | Requires running BeamNG instance |
| Inference | `python scripts/infer.py` | Spawns one collector, no learner |
| Record path | `python record_path.py -p 5000` | Records vehicle trajectory to .npy |
| State debug view | `python scripts/debug_state_viz.py` | Streams live frame+floats to http://127.0.0.1:8080, no saves |

Training and inference require a running game instance (BeamNG via bng_interface).

## Inspecting TensorBoard Logs

Logs are written to `tensorboard/<run_name><suffix>`. A single logical run is **split across multiple directories** by `tensorboard_suffix_schedule` (`config.py:116`): `""` (0–6M steps), `_2` (6–15M), `_3` (15–30M), `_4` (30–45M), etc. To see a whole run, iterate over every directory matching the run name.

Reading uses `EventAccumulator` from `tensorboard`. Run it with the project's virtual environment (activate it, or call its `Scripts\python.exe` directly) rather than the `python` on `PATH`, which may not have `torch`/`tensorboard` installed.

```python
import glob

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run_name = "run_name"  # change to the run you want to inspect
for run_dir in sorted(glob.glob(f"tensorboard/{run_name}*")):
    ea = EventAccumulator(run_dir)
    ea.Reload()
    print("#####", run_dir, "scalars:", len(ea.Tags()["scalars"]))
    for key in ["loss", "loss_test", "grad_norm_history_median", "grad_norm_history_max", "learning_rate", "weight_decay"]:
        events = ea.Scalars(key)
        print(key, [(events[i].step, round(events[i].value, 6)) for i in (0, len(events) // 2, len(events) - 1)])
```

- `ea.Tags()["scalars"]` lists every tag; `ea.Scalars("<tag>")` returns `(step, value)` events.
- Per-parameter `_L2` tags (`layer_*_L2`, `lr_ratio_*_L2`, `exp_avg_*_L2`, `exp_avg_sq_*_L2`) are RMS values, written every ~5 minutes.
- Commonly useful tags: `loss`, `loss_test`, `grad_norm_history_{median,max,d98}`, `learning_rate`, `weight_decay`, `avg_Q_*`, `single_zone_reached_*`, `cumul_number_batches_done`, `cumul_number_frames_played`.
- Per-rollout diagnostics (one event per rollout, at the current step): `avg_reward_per_second_no_crash_or_timeout_penalty_*` (rollout reward with the `crashed_penalty` portion removed, over the true rollout duration), `wheels_off_track_pct_*` (percent of frames with at least one wheel outside the track), `rollout_duration_s_*` (true rollout duration, only for rollouts starting at the beginning zone).
- The GUI can be started with `tensorboard --logdir tensorboard` (use `--logdir_spec` to overlay the split directories of one run).

## Architecture

```
scripts/train.py
  ├── collector_process.py   (N processes, one per game instance)
  │     └── game_instance_manager.py  →  bng_interface.py / tminterface2.py
  └── learner_process.py     (main process, runs training loop)
        └── iqn.py           (Trainer + Inferer + IQN_Network)
```

- **Collectors** run rollouts in a game instance, send transitions via `mp.Queue`
- **Learner** trains on collected transitions, updates shared network via `mp.Lock`
- Shared network weights are exchanged via `share_memory()` + `mp.Value` for step count
- The main process IS the learner (saves one CUDA context)

## Config System

`config_files/config.py` → copied to `config_files/config_copy.py` at startup. The learner and collectors `importlib.reload(config_copy)` periodically, so changes to `config_copy.py` mid-training take effect live without restarting. `config.py` changes do NOT affect a running session.

User-specific paths live in `config_files/user_config.py` (TMInterface paths, TMLoader, ports). Edit this once during setup.

## Known Training Issues (TODO)

These might or might not need to be corrected. Previous attempts to fix them failed to improve performance empirically.

- **Loss is summed, not averaged, over the batch** — `iqn.py:318` applies `torch.sum(...)` to a `batch_size=512` loss, so gradients are ~512× larger than a mean-reduced loss. The logged pre-clip grad norms are ~2k–20k, which means `clip_grad_norm=30` binds on *every* batch (turning the update into a normalized-gradient step) and `clip_grad_value=1000` is a no-op (elements are already ≤ 30). Fix: mean-reduce (or divide by `batch_size`) and re-tune `clip_grad_norm`; drop or raise `clip_grad_value` (`config.py:143`).
- **Weight decay is applied to biases too** — `custom_weight_decay` (`utilities.py:86`) multiplies every `state_dict()` entry, i.e. weights *and* biases. The input-normalization tensors (`float_inputs_mean/std`) are plain attributes, not buffers, so they are *not* decayed. Fix: skip parameters with `ndim <= 1`.
- **Weight decay / LR coupling is confusing (but not a math bug)** — `weight_decay = weight_decay_lr_ratio * learning_rate` then `p *= (1 - weight_decay)` (`learner_process.py:268,529`) is algebraically equal to decoupled AdamW with λ = 1/50. Problems are cosmetic/design: the logged `weight_decay` is the per-step decay (~1e-6), not the coefficient; it vanishes as lr → 0; and `weight_decay_lr_ratio` is really λ. Consider decoupling and renaming.
- **Orientation was wrong (fixed)** — `_orientation_matrix` used to stack right, up, forward, while `float_inputs_mean`/`float_inputs_std` assume right, forward, up. Every BNG frame had its forward/vertical axes and velocity components swapped after normalization, which is a likely cause of the stalled visionless run. It now stacks right, forward, up, and `tests`-style checks in `scripts/` confirm velocity lands at index 57 and zone centers advance along +forward.
- **Policy inputs are sequential but the network used to flatten them** — the 40 upcoming centerline points and the 4 previous actions are sequences. `IQN_Network` now has a dilated 1D-conv encoder over the waypoints (per-point position, deltas, unit direction, log distance, heading change) and a small GRU over the previous-action flags, concatenated with a scalar MLP and a raw skip connection. `conv_head_output_dim = 0` with `use_vision = False` disables the image head, and visionless runs store 1x1x1 frames in the replay buffer instead of 120x160 blanks.
- **`adam_epsilon=1e-4` is high** — default is 1e-8 (`config.py:133`). At 1e-4 it is comparable to `sqrt(exp_avg_sq)` for many parameters (see `lr_ratio_*_L2` saturating near 1e4).
- **Schedule concerns** — `lr_schedule` (`config.py:110`) anneals to 1e-5 at 15M, before the policy can complete laps consistently.

## Key Gotchas

- **No torch.compile on Windows** — `iqn.py:155` disables `torch.compile` on non-Linux; Windows uses `torch.jit.script` instead.
- **CUDA required** — Network runs on CUDA with channels_last memory format.
- **Multiple vehicle instances** — `gpu_collectors_count` in config defaults to 6. Each needs a separate vehicle on `base_tmi_port + i` in a single BeamNG instance.
- **Maps are .npy files** in `maps/`, containing centerline coordinates. Loaded via `map_loader.py`. Map cycle is defined in `config_files/config.py`. Map cycle is not used for BeamNG; instead, a single map is hard-coded to load on each experiment.
- **Virtual checkpoints (VCPs)** — The agent uses virtual checkpoints along the centerline for progress tracking. New trajectory handling for BeamNG is in `bng_trajectory.py`.
- **Replay buffer** — Uses `torchrl.data.ReplayBuffer` with optional `PrioritizedSampler`. Buffer resizing and n-step returns are handled in `buffer_utilities.py` and `buffer_management.py`. `buffer_utilities.py` implements buffer_collate_function(), used to customize torchrl’s ReplayBuffer.sample() method. The most important customization is our implementation of mini-races, a trick to define Q values as the expected sum of undiscounted rewards in the next 7 seconds.

## File Conventions

- `save/` — Checkpoints, weights (`weights1.torch`, `weights2.torch`), `accumulated_stats.joblib`, best runs
- `tensorboard/` — TensorBoard logs, organized by `run_name`
- `maps/` — Map centerline `.npy` files
- `scripts/tools/` — Utility scripts (gbx-to-vcp conversion, video tools)
- `docs/` — Sphinx documentation source
