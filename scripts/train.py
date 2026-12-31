# =======================================================================================================================
# Handle configuration file before running the actual content of train.py
# =======================================================================================================================
"""
Two files named "config.py" and "config_copy.py" coexist in the same folder.

At the beginning of training, parameters are copied from config.py to config_copy.py
During training, config_copy.py will be reloaded at regular time intervals.
config_copy.py is NOT tracked with git, as it is essentially a temporary file.

Training parameters modifications made during training in config_copy.py will be applied on the fly
without losing the existing content of the replay buffer.

The content of config.py may be modified after starting a run: it will have no effect on the ongoing run.
This setup provides the possibility to:
  1) Modify training parameters on the fly
  2) Continue to code, use git, and modify config.py without impacting an ongoing run.
"""

import shutil
from pathlib import Path


def copy_configuration_file():
    base_dir = Path(__file__).resolve().parents[1]
    shutil.copyfile(
        base_dir / "config_files" / "config.py",
        base_dir / "config_files" / "config_copy.py",
    )


if __name__ == "__main__":
    copy_configuration_file()

# =======================================================================================================================
# Actual start of train.py, after copying config.py
# =======================================================================================================================

import argparse
import ctypes
import os
import random
import signal
import sys
import time

import numpy as np
import torch
import torch.multiprocessing as mp
from art import tprint
from torch.multiprocessing import Lock

from config_files import config_copy
from trackmania_rl.agents.iqn import make_untrained_iqn_network
from trackmania_rl.multiprocess.collector_process import collector_process_fn
from trackmania_rl.multiprocess.ghost_replay import GhostReplayMetrics, ghost_replay_process_fn
from trackmania_rl.multiprocess.learner_process import learner_process_fn
from trackmania_rl.multiprocess.shared_vehicle_state import create_shared_vehicle_state_buffer
from trackmania_rl.utilities import set_random_seed

# noinspection PyUnresolvedReferences
torch.backends.cudnn.benchmark = True
torch.set_num_threads(1)
torch.set_float32_matmul_precision("high")
random_seed = 444
set_random_seed(random_seed)

def signal_handler(sig, frame):
    print("Received SIGINT signal. Killing all open Trackmania instances.")
    clear_tm_instances()

    for child in mp.active_children():
        child.kill()

    tprint("Bye bye!", font="tarty1")
    sys.exit()


def clear_tm_instances():
    if config_copy.is_linux:
        os.system("pkill -9 TmForever.exe")
    else:
        os.system("taskkill /F /IM TmForever.exe")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal_handler)

    # Optional CLI overrides for components that can also be controlled from
    # config.py. Unknown arguments are ignored.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ghost-replay", dest="ghost_replay", action="store_true", default=None)
    parser.add_argument("--no-ghost-replay", dest="ghost_replay", action="store_false")
    parser.add_argument("--ghost-replay-n", type=int, default=None)
    parser.add_argument("--ghost-replay-visualize", action="store_true", default=None)
    cli_args, _ = parser.parse_known_args()
    cli_override_lines = []
    if cli_args.ghost_replay is not None:
        value = bool(cli_args.ghost_replay)
        config_copy.ghost_replay_enabled = value
        cli_override_lines.append(f"ghost_replay_enabled = {value!r}")
    if cli_args.ghost_replay_n is not None:
        value = max(0, int(cli_args.ghost_replay_n))
        config_copy.ghost_replay_n_vehicles = value
        cli_override_lines.append(f"ghost_replay_n_vehicles = {value!r}")
    if cli_args.ghost_replay_visualize:
        config_copy.ghost_replay_visualize = True
        cli_override_lines.append("ghost_replay_visualize = True")

    # clear_tm_instances()

    base_dir = Path(__file__).resolve().parents[1]
    if cli_override_lines:
        # Worker processes periodically reload config_copy.py, so persist CLI
        # overrides there as well as applying them to the imported module.
        with open(base_dir / "config_files" / "config_copy.py", "a", encoding="utf-8") as config_file:
            config_file.write("\n# CLI overrides from scripts/train.py\n")
            config_file.write("\n".join(cli_override_lines) + "\n")
    save_dir = base_dir / "save" / config_copy.run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_base_dir = base_dir / "tensorboard"

    # # Copy Angelscript plugin to TMInterface dir
    # shutil.copyfile(
    #     base_dir / "trackmania_rl" / "tmi_interaction" / "Python_Link.as",
    #     config_copy.target_python_link_path,
    # )

    print("Run:\n\n")
    tprint(config_copy.run_name, font="tarty4")
    print("\n" * 2)
    tprint("Linesight", font="tarty1")
    print("\n" * 2)
    print("Training is starting!")

    # if config_copy.is_linux:
    #     os.system(f"chmod +x {config_copy.linux_launch_game_path}")

    # Prepare multi process utilities
    shared_steps = mp.Value(ctypes.c_int64)
    shared_steps.value = 0
    ghost_replay_enabled = bool(getattr(config_copy, "ghost_replay_enabled", False))
    ghost_n = max(0, int(getattr(config_copy, "ghost_replay_n_vehicles", 6))) if ghost_replay_enabled else 0
    ghost_replay_enabled = ghost_replay_enabled and ghost_n > 0
    if ghost_replay_enabled:
        ghost_input_queue = mp.Queue(
            maxsize=max(1, int(getattr(config_copy, "ghost_replay_queue_size", 64)))
        )
        ghost_metrics = GhostReplayMetrics()
    else:
        ghost_input_queue = None
        ghost_metrics = None
    shared_vehicle_states = create_shared_vehicle_state_buffer(config_copy.gpu_collectors_count + ghost_n)
    rollout_queues = [mp.Queue(config_copy.max_rollout_queue_size) for _ in range(config_copy.gpu_collectors_count)]
    shared_network_lock = Lock()
    game_spawning_lock = Lock()
    _, uncompiled_shared_network = make_untrained_iqn_network(jit=config_copy.use_jit, is_inference=False)
    uncompiled_shared_network.share_memory()

    # Start worker process
    collector_processes = [
        mp.Process(
            target=collector_process_fn,
            args=(
                rollout_queue,
                uncompiled_shared_network,
                shared_network_lock,
                game_spawning_lock,
                shared_steps,
                base_dir,
                save_dir,
                config_copy.base_tmi_port + process_number,
                process_number,
                shared_vehicle_states,
                ghost_input_queue,
                ghost_metrics,
            ),
        )
        for rollout_queue, process_number in zip(rollout_queues, range(config_copy.gpu_collectors_count))
    ]
    for collector_process in collector_processes:
        collector_process.start()

    ghost_process = None
    if ghost_replay_enabled:
        ghost_process = mp.Process(
            target=ghost_replay_process_fn,
            args=(
                ghost_input_queue,
                shared_vehicle_states,
                config_copy.gpu_collectors_count,
                ghost_n,
                ghost_metrics,
            ),
            daemon=True,
        )
        ghost_process.start()

    # Start learner process
    learner_process_fn(
        rollout_queues,
        uncompiled_shared_network,
        shared_network_lock,
        shared_steps,
        base_dir,
        save_dir,
        tensorboard_base_dir,
        ghost_metrics,
    )  # Turn main process into learner process instead of starting a new one, this saves 1 CUDA context

    for collector_process in collector_processes:
        collector_process.join()
    if ghost_process is not None:
        ghost_process.terminate()
        ghost_process.join(timeout=2)
