"""Ghost replay: recycle vehicle-ignoring rollouts as synthetic traffic.

Some collector rollouts are run "blind": the policy ignores other vehicles
(zero other-vehicle observations, no overlap / relative-advancement rewards)
and drives as if it were alone on the track. Because those rollouts are not
reacting to traffic, their shared-memory slot trajectories can safely be
replayed later as non-reacting background vehicles ("ghosts").

Collectors submit qualifying trajectories to a small multiprocessing queue
(the ghost buffer). A single ghost process drains that queue, keeps a bounded
in-memory buffer of trajectories, and once the buffer reaches a minimum size
uniformly samples trajectories to replay concurrently into extra shared
vehicle-state slots. Real collectors read the shared buffer as usual, so they
see ghosts as ordinary other vehicles.

Timing is driven by a dummy BeamNG vehicle extension
(``beamng/linesightGhostVehicle.lua``) that connects to a dedicated control
port. Whenever the dummy vehicle reaches a global 100-physics-tick boundary
(50 ms of simulation time), it sends a ``TICK <step> <sim_time>`` line. The
ghost process advances all ghost trajectories by exactly one frame, publishes
the updated rows (with ``sim_time`` rewritten to the current simulation time),
and replies with the active ghost positions for optional debug-sphere drawing.
If a ghost slot is not actively replaying (buffer not ready, replay disabled,
control vehicle disconnected, or stale control connection), the slot is
cleared to NaN so collectors never observe stale ghost data.

All features are optional: if ``ghost_replay_enabled`` is false at launch,
collectors do not create ghost trajectories, no extra slots are allocated and
no ghost process is started.
"""

from __future__ import annotations

import importlib
import queue
import random
import socket
import time

import numpy as np
import torch.multiprocessing as mp

from trackmania_rl.multiprocess.shared_vehicle_state import (
    OFF_TRACK_COLUMN,
    SIM_TIME_COLUMN,
    STATE_DIM,
    SharedVehicleState,
)
from trackmania_rl.utilities import set_random_seed

DEFAULT_GHOST_PORT = 8488
GHOST_CONTROL_HOST = "127.0.0.1"

GHOST_METRIC_FIELDS = (
    "blind_source_rollouts_started",
    "ghost_rollouts_candidate",
    "ghost_rollouts_saved",
    "ghost_rollouts_rejected_filter",
    "ghost_rollouts_dropped_queue_full",
    "ghost_buffer_size",
    "ghost_buffer_ready",
    "ghost_replays_started",
    "ghost_replays_completed",
    "ghost_frames_injected",
    "ghost_active_vehicles",
    "ghost_ticks_received",
    "ghost_control_connected",
)


class GhostReplayMetrics:
    """Small process-shared metrics block for TensorBoard logging."""

    def __init__(self):
        self._values = mp.Array("d", len(GHOST_METRIC_FIELDS))
        self._index = {name: i for i, name in enumerate(GHOST_METRIC_FIELDS)}

    def increment(self, name: str, delta: float = 1.0) -> None:
        idx = self._index[name]
        with self._values.get_lock():
            self._values[idx] += delta

    def set(self, name: str, value: float) -> None:
        idx = self._index[name]
        with self._values.get_lock():
            self._values[idx] = float(value)

    def get(self, name: str) -> float:
        return float(self._values[self._index[name]])

    def snapshot(self) -> dict[str, float]:
        with self._values.get_lock():
            return {name: float(self._values[i]) for i, name in enumerate(GHOST_METRIC_FIELDS)}


def ghost_trajectory_skip_steps(config=None) -> int:
    """Number of leading frames discarded from every ghost trajectory."""
    if config is None:
        from config_files import config_copy as config

    frame_dt_s = float(getattr(config, "ms_per_action", 50.0)) / 1000.0
    skip_initial_s = float(getattr(config, "ghost_replay_skip_initial_s", 2.0))
    if frame_dt_s <= 0.0 or skip_initial_s <= 0.0:
        return 0
    return max(0, round(skip_initial_s / frame_dt_s))


def prepare_ghost_trajectory(
    trajectory,
    crashed: bool = False,
    started_at_random_zone: bool = True,
) -> np.ndarray | None:
    """Validate, trim the initial prefix, and filter a ghost trajectory.

    Returns the trimmed contiguous float32 trajectory, or ``None`` if the
    rollout does not qualify. The first ``ghost_replay_skip_initial_s`` seconds
    are excluded; all length / duration / quality thresholds apply to the
    remaining trajectory.
    """
    from config_files import config_copy

    if crashed or not started_at_random_zone or trajectory is None:
        return None
    traj = np.asarray(trajectory, dtype=np.float32)
    if traj.ndim != 2 or traj.shape[1] != STATE_DIM or traj.shape[0] == 0:
        return None
    if not np.all(np.isfinite(traj)):
        return None

    skip_steps = ghost_trajectory_skip_steps(config_copy)
    if skip_steps > 0:
        if skip_steps >= traj.shape[0]:
            return None
        traj = traj[skip_steps:]

    min_steps = int(getattr(config_copy, "ghost_replay_min_steps", 200))
    if traj.shape[0] < min_steps:
        return None

    frame_dt_s = float(getattr(config_copy, "ms_per_action", 50.0)) / 1000.0
    min_duration_s = float(getattr(config_copy, "ghost_replay_min_duration_s", 10.0))
    duration_s = traj.shape[0] * frame_dt_s
    if duration_s < min_duration_s:
        return None

    max_off_track_fraction = float(getattr(config_copy, "ghost_replay_max_off_track_fraction", 0.5))
    off_track_fraction = float(np.mean(np.asarray(traj[:, OFF_TRACK_COLUMN]) > 0.5))
    if off_track_fraction > max_off_track_fraction:
        return None

    min_mean_speed_mps = float(getattr(config_copy, "ghost_replay_min_mean_speed_mps", 0.0))
    if min_mean_speed_mps > 0.0:
        mean_speed_mps = float(np.mean(np.linalg.norm(np.asarray(traj[:, 3:6]), axis=1)))
        if mean_speed_mps < min_mean_speed_mps:
            return None

    return np.ascontiguousarray(traj, dtype=np.float32)


def ghost_trajectory_passes_filters(
    trajectory,
    crashed: bool = False,
    started_at_random_zone: bool = True,
) -> bool:
    """Return whether a blind, random-zone rollout qualifies for ghost replay."""
    return prepare_ghost_trajectory(
        trajectory,
        crashed=crashed,
        started_at_random_zone=started_at_random_zone,
    ) is not None


def submit_ghost_trajectory(
    ghost_input_queue,
    metrics: GhostReplayMetrics | None,
    trajectory,
    crashed: bool = False,
    started_at_random_zone: bool = True,
) -> bool:
    """Filter, trim, and enqueue one blind rollout trajectory for ghosts."""
    if ghost_input_queue is None:
        return False
    if metrics is not None:
        metrics.increment("ghost_rollouts_candidate")

    payload = prepare_ghost_trajectory(
        trajectory,
        crashed=crashed,
        started_at_random_zone=started_at_random_zone,
    )
    if payload is None:
        if metrics is not None:
            metrics.increment("ghost_rollouts_rejected_filter")
        return False

    try:
        ghost_input_queue.put_nowait(payload)
    except queue.Full:
        if metrics is not None:
            metrics.increment("ghost_rollouts_dropped_queue_full")
        return False

    if metrics is not None:
        metrics.increment("ghost_rollouts_saved")
    return True


def _drain_ghost_queue(ghost_input_queue, buffer: list[np.ndarray], max_rollouts: int) -> None:
    while True:
        try:
            item = ghost_input_queue.get_nowait()
        except queue.Empty:
            break
        except Exception:  # noqa: BLE001 - queue closed during shutdown
            break
        traj = np.asarray(item, dtype=np.float32)
        if traj.ndim != 2 or traj.shape[1] != STATE_DIM or traj.shape[0] == 0:
            continue
        buffer.append(traj)
        while len(buffer) > max_rollouts:
            buffer.pop(0)


def _clear_ghost_states(ghost_states) -> None:
    for state in ghost_states:
        state.clear()


def _deactivate_all_ghosts(ghost_states, active, metrics: GhostReplayMetrics | None) -> None:
    """Clear every ghost slot and forget active replay cursors."""
    _clear_ghost_states(ghost_states)
    for slot in range(len(active)):
        active[slot] = None
    if metrics is not None:
        metrics.set("ghost_active_vehicles", 0.0)


def _advance_ghosts(
    ghost_states,
    active,
    buffer: list[np.ndarray],
    buffer_ready: bool,
    sim_time: float | None,
    metrics: GhostReplayMetrics,
) -> list[tuple[float, float, float]]:
    """Advance every active ghost by one 50 ms frame and publish its slot."""
    if not buffer_ready or not ghost_states:
        # A slot with no active replay must not keep its last finite snapshot.
        _deactivate_all_ghosts(ghost_states, active, metrics)
        return []

    positions: list[tuple[float, float, float]] = []
    active_count = 0
    for slot, state in enumerate(ghost_states):
        entry = active[slot]
        if entry is None:
            entry = [random.choice(buffer), 0]
            active[slot] = entry
            metrics.increment("ghost_replays_started")
        else:
            entry[1] += 1
            if entry[1] >= len(entry[0]):
                metrics.increment("ghost_replays_completed")
                entry = [random.choice(buffer), 0]
                active[slot] = entry
                metrics.increment("ghost_replays_started")

        row = entry[0][entry[1]].copy()
        if sim_time is not None and np.isfinite(sim_time):
            # Replayed rows were recorded at an earlier session time. Rewrite
            # their timestamp to the current simulation time so consumers can
            # compute valid relative-advancement rates and detect jumps.
            row[SIM_TIME_COLUMN] = np.float32(sim_time)
        state.publish_slot(row)
        metrics.increment("ghost_frames_injected")
        active_count += 1

        if np.all(np.isfinite(row[:3])):
            positions.append((float(row[0]), float(row[1]), float(row[2])))

    metrics.set("ghost_active_vehicles", float(active_count))
    return positions


def _format_tick_reply(step_index: int, positions: list[tuple[float, float, float]]) -> bytes:
    parts = ["OK", str(int(step_index)), str(len(positions))]
    for x, y, z in positions:
        parts.append(f"{float(x):.4f}")
        parts.append(f"{float(y):.4f}")
        parts.append(f"{float(z):.4f}")
    return (" ".join(parts) + "\n").encode("ascii")


def _parse_tick_line(line: bytes) -> tuple[int, float | None] | None:
    text = line.decode("ascii", "ignore").strip()
    parts = text.split()
    if len(parts) < 2 or parts[0] != "TICK":
        return None
    try:
        step_index = round(float(parts[1]))
    except (TypeError, ValueError):
        return None
    sim_time = None
    if len(parts) >= 3:
        try:
            sim_time = float(parts[2])
        except (TypeError, ValueError):
            sim_time = None
    return step_index, sim_time


def _create_control_server(port: int) -> socket.socket:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((GHOST_CONTROL_HOST, int(port)))
    server.listen(1)
    server.setblocking(False)
    return server


def ghost_replay_process_fn(
    ghost_input_queue,
    shared_vehicle_states,
    num_collector_slots: int,
    num_ghost_slots: int,
    metrics: GhostReplayMetrics | None = None,
):
    """Single process advancing ghosts on simulation clock ticks from the dummy vehicle."""
    from config_files import config_copy

    set_random_seed(444 + int(num_collector_slots))
    if metrics is None:
        metrics = GhostReplayMetrics()

    ghost_states = [
        SharedVehicleState(shared_vehicle_states, int(num_collector_slots) + slot)
        for slot in range(int(num_ghost_slots))
    ]
    _clear_ghost_states(ghost_states)

    buffer: list[np.ndarray] = []
    active: list[list | None] = [None] * len(ghost_states)
    server = None
    client = None
    client_buffer = b""
    last_step_index: int | None = None
    last_positions: list[tuple[float, float, float]] = []
    last_tick_wall = 0.0
    stale_cleared = False
    last_config_reload = 0.0
    last_bind_attempt = -1e9
    last_bind_error_log = -1e9
    port = int(getattr(config_copy, "ghost_replay_port", DEFAULT_GHOST_PORT))

    def drop_client(reason: str | None = None) -> None:
        nonlocal client, client_buffer, last_step_index, last_positions, stale_cleared
        if client is not None:
            try:
                client.close()
            except OSError:
                pass
            client = None
            print(f"[GHOST] control vehicle disconnected{': ' + reason if reason else ''}", flush=True)
        client_buffer = b""
        last_step_index = None
        last_positions = []
        stale_cleared = False
        metrics.set("ghost_control_connected", 0.0)
        _deactivate_all_ghosts(ghost_states, active, metrics)

    try:
        while True:
            now = time.monotonic()
            if now - last_config_reload >= 1.0:
                try:
                    importlib.reload(config_copy)
                except Exception as exc:  # noqa: BLE001 - transient while config_copy is written
                    print(f"[GHOST] config reload failed: {exc}", flush=True)
                last_config_reload = now

            max_rollouts = max(
                1,
                int(getattr(config_copy, "ghost_replay_buffer_max_rollouts", 256)),
            )
            _drain_ghost_queue(ghost_input_queue, buffer, max_rollouts)
            metrics.set("ghost_buffer_size", float(len(buffer)))

            min_rollouts = max(
                1,
                int(getattr(config_copy, "ghost_replay_buffer_min_rollouts", 6)),
            )
            buffer_ready = (
                len(buffer) >= min_rollouts
                and len(ghost_states) > 0
                and bool(getattr(config_copy, "ghost_replay_enabled", True))
            )
            metrics.set("ghost_buffer_ready", 1.0 if buffer_ready else 0.0)

            if server is None:
                if now - last_bind_attempt >= 2.0:
                    last_bind_attempt = now
                    try:
                        server = _create_control_server(port)
                        print(
                            f"[GHOST] listening for dummy ghost vehicle on {GHOST_CONTROL_HOST}:{port}",
                            flush=True,
                        )
                    except OSError as exc:
                        if now - last_bind_error_log >= 10.0:
                            last_bind_error_log = now
                            print(
                                f"[GHOST] cannot bind control port {port}: {exc}; retrying",
                                flush=True,
                            )
                if server is None:
                    if client is None:
                        _deactivate_all_ghosts(ghost_states, active, metrics)
                        metrics.set("ghost_control_connected", 0.0)
                    time.sleep(0.05)
                    continue

            if client is None:
                try:
                    conn, addr = server.accept()
                except (TimeoutError, BlockingIOError):
                    conn = None
                except OSError as exc:
                    print(f"[GHOST] control accept failed: {exc}", flush=True)
                    conn = None
                if conn is not None:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    conn.settimeout(0.05)
                    client = conn
                    client_buffer = b""
                    last_tick_wall = time.monotonic()
                    stale_cleared = False
                    metrics.set("ghost_control_connected", 1.0)
                    # Start a fresh replay session on every (re)connect.
                    _deactivate_all_ghosts(ghost_states, active, metrics)
                    print(f"[GHOST] control vehicle connected from {addr[0]}:{addr[1]}", flush=True)
                else:
                    time.sleep(0.01)
                    continue

            # Receive at most one chunk. The short socket timeout keeps the
            # queue drain/config reload loop responsive while waiting for ticks.
            disconnect_reason = None
            try:
                chunk = client.recv(4096)
                if not chunk:
                    disconnect_reason = "peer closed"
                else:
                    client_buffer += chunk
            except TimeoutError:
                pass
            except OSError as exc:
                disconnect_reason = str(exc)

            if disconnect_reason is not None:
                drop_client(disconnect_reason)
                continue

            while client is not None and b"\n" in client_buffer:
                line, client_buffer = client_buffer.split(b"\n", 1)
                if not line.strip():
                    continue
                parsed = _parse_tick_line(line)
                if parsed is None:
                    try:
                        client.sendall(b"ERR bad_tick\n")
                    except OSError:
                        drop_client("send failed")
                        break
                    continue

                step_index, sim_time = parsed
                last_tick_wall = time.monotonic()
                stale_cleared = False
                metrics.increment("ghost_ticks_received")

                if last_step_index is not None and step_index <= last_step_index:
                    # Duplicate/out-of-order boundary: acknowledge without
                    # advancing trajectories a second time.
                    positions = last_positions
                else:
                    last_step_index = step_index
                    positions = _advance_ghosts(
                        ghost_states,
                        active,
                        buffer,
                        buffer_ready,
                        sim_time,
                        metrics,
                    )
                    last_positions = positions

                visualize = bool(getattr(config_copy, "ghost_replay_visualize", False))
                reply = _format_tick_reply(step_index, positions if visualize else [])
                try:
                    client.sendall(reply)
                except OSError as exc:
                    drop_client(f"send failed: {exc}")
                    break

            if client is None:
                continue

            timeout_s = float(getattr(config_copy, "ghost_replay_control_timeout_s", 2.0))
            if (
                timeout_s > 0.0
                and not stale_cleared
                and time.monotonic() - last_tick_wall > timeout_s
            ):
                # A connected dummy vehicle stopped ticking (e.g. extension
                # disabled or vehicle removed without closing the socket).
                # Clear ghost slots so collectors do not consume stale data.
                _deactivate_all_ghosts(ghost_states, active, metrics)
                last_positions = []
                stale_cleared = True
    finally:
        drop_client("shutdown")
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        _clear_ghost_states(ghost_states)
