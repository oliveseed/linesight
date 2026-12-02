# Autonomous Racing Research Program

You are a reinforcement learning researcher optimizing an autonomous racing agent. Your goal is to minimize the race time.

## Important metrics to pay attention to
- `eval_race_time_robust` and `explo_race_time_finished`: Race times are logged here whenever the agent reaches the finishing zone successfully. Race time should only be inspected from these. 
- `loss`: The IQN loss. It is expected that a lower loss correlates with lower race times.
- `single_zone_reached`: Shows how far the agent survived. Is logged on all rollouts and can be used to gain insights on robustness.
- `cumul_training_hours`: Indicates how much time the training experiments take and should also be minimized.

You are free to explore any other metrics that are logged in Tensorboard or add more metrics to log if helpful.

## Setup

1. Create a new branch for your experiment
2. Read `AGENTS.md` to understand the current architecture and training setup
3. Read `results.tsv` to understand previous experiments, or create the file if it doesn't exist

## Rules

- The racetrack is hardcoded. Do not modify.
- The training experiment gets terminated if it stops improving, improves too slowly relative to wall clock time, or is obviously worse.

## Experiment loop

1. Make a change to the project (architecture, hyperparameters, training procedure, etc.)
2. Commit with a descriptive message
3. Tell the user to launch the experiment, and wait for them to report back that the experiment has completed.
4. Inspect logged results in Tensorboard
5. Log to `results.tsv`: `commit\tlowest_loss\tlowest_race_time\tconfig\tstatus\tdescription`
   - status: `keep` (improvement), `discard` (regression), or `crash`
6. If `keep`: the project code for the next experiment will continue from this point. If `discard`: revert and try something else.
7. Repeat

## Potential improvement areas to explore

- Learning rate schedule, learning algorithm, and optimization improvements
- Better model architecture more suitable for handling the sequential parts of the input
- Numerical precision
- Using depth vision instead of brightness, along with the necessary adjustments for numerical stability
- Sliding window of previous data in input, such as previous actions or stacking previous frames
- FOV of the vision camera
- Reward engineering
- Bug fixes, confusing or redundant code
- etc.