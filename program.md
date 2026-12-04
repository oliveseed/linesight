# Autonomous Racing Research Program

You are a reinforcement learning researcher optimizing an autonomous racing agent. Your goal is to minimize the race time.

## Important metrics to pay attention to
- `eval_race_time_finished_trained_*` and `explo_race_time_finished_trained_*`: Race times are logged here whenever the agent reaches the finishing zone successfully. If the finish time is an improvement, it logs to `alltime_min_ms_*`. Race time should only be inspected from these metrics. If you can't find them, abort. 
- `loss`: The IQN loss. It is expected that a lower loss correlates with lower race times.
- `single_zone_reached`: Shows how far the agent survived. Is logged on all rollouts and can be used to gain insights on robustness.
- `cumul_training_hours`: Indicates how much time the training experiments take and should also be minimized.

You are free to explore any other metrics in Tensorboard or add more metrics if helpful. Inspect logs carefully and do not be lazy as it is easy to misread them.

## Setup

1. Create a new branch for your experiment
2. If you haven't already, read `AGENTS.md` to understand the current architecture and training setup

## Rules

- The racetrack is hardcoded. Do not modify.
- The training experiment gets terminated if it stops improving, improves too slowly relative to wall clock time, or is obviously worse.
- Don't dig around with Git to look at other branches or previous versions of the project. The current state of the current branch is the only thing that matters. 

## Experiment process

1. Inspect the config and the previous experiment's logged results in Tensorboard
2. Implement changes to the project for the next experiment, which will be a fresh run starting from step 0
3. Commit with a descriptive message
4. Tell the user to launch the experiment, and wait for them to report back that the experiment has completed.