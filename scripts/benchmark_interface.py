"""Benchmark the BeamNG <-> collector vehicle interface.

This script drives a live BeamNG.drive instance through its MCP server
(http://127.0.0.1:29292/mcp by default). It spawns N vehicles, loads the
``linesightVehicle`` Lua extension into each one, connects each vehicle to its
own collector process and runs lockstep communication steps while measuring
where the wall-clock time goes.

Per communication step it records:
  * collector work: state decode, float feature building, optional exploration
    policy inference, and sending the action + STEP_COMPLETE;
  * Lua-side work: state gathering, state send, and blocking in the socket
    receive while the collector computes;
  * fleet-wide physics blocked time (from the first vehicle entering its
    decision hook to the last vehicle leaving it);
  * wall time spent running physics between decision ticks;
  * collector waiting time for the next state (i.e. waiting for the simulation),
    split into waiting for slower collectors and waiting for physics;
  * simulation speed (sim time / wall time).

The extension's opt-in benchmark hooks (``M.startBenchmark`` /
``M.dumpBenchmark``) are used to obtain the exact Lua-side timestamps without
changing the wire protocol.

Examples:
    python scripts/benchmark_interface.py
    python scripts/benchmark_interface.py --vehicles 1,2,4,6 --steps 100
    python scripts/benchmark_interface.py --sync-mode global --policy on
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import queue
import shutil
import socket
import struct
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

HOST = "127.0.0.1"
STEP_COMPLETE = 100
SET_ACTION = 3
SYNC_PERIOD = 100  # physics steps between communications (50 ms at 0.5 ms/step)


# ---------------------------------------------------------------------------
# MCP helpers (run in the parent process)
# ---------------------------------------------------------------------------
def _mcp_client(url: str):
    from trackmania_rl.tmi_interaction.bng_interface import BeamNGMCP

    return BeamNGMCP(url)


def mcp_vehicle_ids(mcp) -> list[int]:
    raw = mcp.call_tool("get_vehicles")
    vehicles = json.loads(raw)
    return sorted(int(v["id"]) for v in vehicles)


def _wait_until(predicate, timeout: float = 15.0, interval: float = 0.1):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    return last


def run_vehicle_lua_sync(mcp, vehicle_id: int, code: str, marker: str, timeout: float = 5.0) -> str:
    """Queue Lua in one vehicle VM and wait for its result containing marker.

    The MCP tool returns the result of the previously queued snippet, so the
    result of ``code`` is observed on the next call.
    """
    mcp.run_vehicle_lua(vehicle_id, code)
    time.sleep(0.03)
    deadline = time.time() + timeout
    while time.time() < deadline:
        raw = mcp.run_vehicle_lua(vehicle_id, "return '__LINESIGHT_NOOP__'")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            value = payload.get(str(vehicle_id))
            if value is None and len(payload) == 1:
                value = next(iter(payload.values()))
            if isinstance(value, str) and marker in value:
                return value
        time.sleep(0.03)
    raise TimeoutError(f"timed out waiting for Lua result from vehicle {vehicle_id}")


def ensure_vehicle_count(mcp, target: int, model: str, config: str, anchor_ids: set[int]) -> list[int]:
    ids = mcp_vehicle_ids(mcp)
    while len(ids) > target:
        # Remove spawned extras first; only remove initial vehicles if needed.
        removable = [vid for vid in ids if vid not in anchor_ids]
        victim = removable[-1] if removable else ids[-1]
        mcp.call_tool("remove_vehicle", id=victim)
        ids = _wait_until(lambda: mcp_vehicle_ids(mcp) if victim not in mcp_vehicle_ids(mcp) else None, timeout=5.0)
        if not ids:
            ids = mcp_vehicle_ids(mcp)
    while len(ids) < target:
        before = set(ids)
        mcp.call_tool("spawn", model=model, config=config, add=True)
        new_ids = _wait_until(
            lambda: (lambda cur: cur if len(cur) > len(before) else None)(mcp_vehicle_ids(mcp)),
            timeout=10.0,
        )
        ids = new_ids or mcp_vehicle_ids(mcp)
        if len(ids) <= len(before):
            raise RuntimeError(f"spawn did not add a vehicle (ids={ids})")
    return sorted(ids)


def configure_vehicle(mcp, vehicle_id: int, index: int, settle_s: float = 0.12):
    # Move vehicles apart so their physics is independent.
    x = (index % 4) * 20.0
    y = (index // 4) * 20.0
    try:
        mcp.call_tool("recover_vehicle", id=vehicle_id)
    except Exception:
        pass
    mcp.call_tool("set_position", id=vehicle_id, pos={"x": x, "y": y, "z": 0.5})
    time.sleep(settle_s)


def ensure_deterministic_physics(mcp):
    mcp.call_tool("run_lua", code="be:setPhysicsDeterministic(true) return 'ok'")
    state = json.loads(mcp.call_tool("get_simulation_state"))
    if not state.get("deterministic"):
        raise RuntimeError(f"could not enable deterministic physics: {state}")
    return state


# ---------------------------------------------------------------------------
# Collector worker process
# ---------------------------------------------------------------------------
def decode_state(raw: bytes) -> dict:
    from trackmania_rl.tmi_interaction.bng_interface import STATE_FIELDS, STATE_STRUCT

    values = STATE_STRUCT.unpack(raw)
    state = dict(zip((name for name, _ in STATE_FIELDS), values))
    state["position"] = (state.pop("x"), state.pop("y"), state.pop("z"))
    state["velocity"] = (state.pop("vx"), state.pop("vy"), state.pop("vz"))
    state["angular_velocity"] = (
        state.pop("roll_angular"),
        state.pop("pitch_angular"),
        state.pop("yaw_angular"),
    )
    state["forward_vector"] = (
        state.pop("forward_vector_x"),
        state.pop("forward_vector_y"),
        state.pop("forward_vector_z"),
    )
    state["up_vector"] = (
        state.pop("up_vector_x"),
        state.pop("up_vector_y"),
        state.pop("up_vector_z"),
    )
    state["right_vector"] = (
        state.pop("right_vector_x"),
        state.pop("right_vector_y"),
        state.pop("right_vector_z"),
    )
    state["slips"] = (
        state.pop("fl_slip"),
        state.pop("fr_slip"),
        state.pop("rl_slip"),
        state.pop("rr_slip"),
    )
    state["downforces"] = (
        state.pop("fl_downforce"),
        state.pop("fr_downforce"),
        state.pop("rl_downforce"),
        state.pop("rr_downforce"),
    )
    state["materials"] = (
        state.pop("fl_material"),
        state.pop("fr_material"),
        state.pop("rl_material"),
        state.pop("rr_material"),
    )
    state["braketemps"] = (
        state.pop("fl_braketemp"),
        state.pop("fr_braketemp"),
        state.pop("rl_braketemp"),
        state.pop("rr_braketemp"),
    )
    return state


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("vehicle closed the connection")
        buf.extend(chunk)
    return bytes(buf)


def pack_action(action: dict) -> bytes:
    return struct.pack(
        "<I7B",
        SET_ACTION,
        bool(action.get("left", False)),
        bool(action.get("right", False)),
        bool(action.get("center", False)),
        bool(action.get("increase_throttle", False)),
        bool(action.get("increase_brake", False)),
        bool(action.get("reset_throttle", False)),
        bool(action.get("reset_brake", False)),
    )


def collector_worker(
    worker_index: int,
    task_q,
    result_q,
    base_dir_str: str,
    load_policy: bool,
    weights_path: str,
    use_jit: bool,
    fixed_action_idx: int,
):
    import numpy as np

    base_dir = Path(base_dir_str)
    if str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))

    try:
        from config_files import config_copy
        from trackmania_rl.agents.iqn import Inferer, make_untrained_iqn_network
        from trackmania_rl.bng_trajectory import get_vcp_centers_from_file
        from trackmania_rl.tmi_interaction.bng_interface import STATE_STRUCT
        from trackmania_rl.tmi_interaction.inference_game_instance_manager import GameInstanceManager
        from trackmania_rl import contact_materials

        # BeamNG can report contact material ids not present in the TM table
        # (e.g. 0 while a wheel is not touching the ground). Treat them as "other".
        contact_materials.physics_behavior_fromint.setdefault(0, 4)

        inferer = None
        net = None
        if load_policy:
            import torch
            from trackmania_rl.utilities import set_random_seed

            set_random_seed(worker_index)
            torch.backends.cudnn.benchmark = True
            torch.set_num_threads(1)
            torch.set_float32_matmul_precision("high")
            net, _ = make_untrained_iqn_network(use_jit, is_inference=True)
            net.load_state_dict(torch.load(weights_path, weights_only=False))
            net.eval()
            inferer = Inferer(net, config_copy.iqn_k, config_copy.tau_epsilon_boltzmann)
            inferer.epsilon = 0.0
            inferer.epsilon_boltzmann = 0.0
            inferer.is_explo = False

            frame_shape = (
                (1, config_copy.H_downsized, config_copy.W_downsized)
                if config_copy.use_vision
                else (1, 1, 1)
            )
            warm_frame = np.zeros(frame_shape, dtype=np.uint8)
            warm_floats = np.random.rand(config_copy.float_input_dim).astype(np.float32)
            for _ in range(5):
                inferer.get_exploration_action(warm_frame, warm_floats)

        # Feature builder used by the real collector rollout.
        gim = GameInstanceManager(
            game_spawning_lock=None,
            max_overall_duration_ms=config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms,
            max_minirace_duration_ms=config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms,
            tmi_port=0,
        )
        zone_centers = get_vcp_centers_from_file(
            trajectory_path=base_dir / "maps" / "nord1.npy", config=config_copy
        )
        start_zone_idx = config_copy.n_zone_centers_extrapolate_before_start_of_map
        frame_shape = (
            (1, config_copy.H_downsized, config_copy.W_downsized)
            if config_copy.use_vision
            else (1, 1, 1)
        )
        frame = np.zeros(frame_shape, dtype=np.uint8)
        result_q.put(("startup_ready", worker_index, None))
    except Exception as exc:  # noqa: BLE001
        result_q.put(("startup_error", worker_index, repr(exc)))
        return

    while True:
        task = task_q.get()
        if task is None:
            break
        if task.get("type") != "run":
            continue
        port = int(task["port"])
        steps = int(task["steps"])
        use_policy = bool(task["use_policy"])
        fixed_action = int(task["fixed_action"])

        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((HOST, port))
        server.listen(1)
        server.settimeout(30.0)
        result_q.put(("ready", worker_index, None))
        try:
            conn, _addr = server.accept()
        except Exception as exc:  # noqa: BLE001
            server.close()
            result_q.put(("error", worker_index, f"accept failed: {exc!r}"))
            continue
        finally:
            try:
                server.close()
            except OSError:
                pass
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        result_q.put(("connected", worker_index, None))

        cmd = task_q.get()
        if cmd is None:
            conn.close()
            break
        if cmd != "go":
            conn.close()
            result_q.put(("error", worker_index, f"expected go, got {cmd!r}"))
            continue

        records = []
        action_history = []
        prev_send_end = None
        run_start = time.perf_counter_ns()
        error = None
        try:
            for k in range(steps):
                t_recv_start = time.perf_counter_ns()
                raw = recv_exact(conn, STATE_STRUCT.size)
                t_recv_done = time.perf_counter_ns()
                wait_before_state = (t_recv_done - (prev_send_end if prev_send_end is not None else run_start)) * 1e-9

                state = decode_state(raw)
                t_parsed = time.perf_counter_ns()

                # Same float feature construction as the collector rollout.
                floats = gim._build_float_inputs(
                    state,
                    start_zone_idx,
                    zone_centers,
                    0.0,
                    0.0,
                    np.zeros(1, dtype=np.float32),
                    action_history,
                )
                frame = np.zeros(frame_shape, dtype=np.uint8)
                t_features = time.perf_counter_ns()

                if use_policy:
                    action_idx, _greedy, _value, _qvals = inferer.get_exploration_action(frame, floats)
                else:
                    action_idx = fixed_action
                action_history.append(action_idx)
                t_policy = time.perf_counter_ns()

                action_bytes = pack_action(config_copy.inputs[action_idx])
                conn.sendall(action_bytes)
                t_action_sent = time.perf_counter_ns()
                conn.sendall(struct.pack("<I", STEP_COMPLETE))
                t_complete_sent = time.perf_counter_ns()

                records.append(
                    {
                        "wait_before_state": wait_before_state,
                        "parse": (t_parsed - t_recv_done) * 1e-9,
                        "features": (t_features - t_parsed) * 1e-9,
                        "policy": (t_policy - t_features) * 1e-9 if use_policy else 0.0,
                        "send_action": (t_action_sent - t_policy) * 1e-9,
                        "send_complete": (t_complete_sent - t_action_sent) * 1e-9,
                        "collector_busy": (t_complete_sent - t_recv_done) * 1e-9,
                        "sim_time": float(state["sim_time"]),
                        "action_idx": int(action_idx),
                        "t_recv_done_ns": t_recv_done,
                        "t_complete_sent_ns": t_complete_sent,
                    }
                )
                prev_send_end = t_complete_sent
        except Exception as exc:  # noqa: BLE001
            import traceback

            error = traceback.format_exc()
        finally:
            try:
                conn.close()
            except OSError:
                pass
        result_q.put(
            (
                "data",
                worker_index,
                {
                    "records": records,
                    "error": error,
                    "steps": len(records),
                    "use_policy": use_policy,
                },
            )
        )


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def percentile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def parse_lua_dump(text: str):
    # Format: "mode|count;n,enter_us,gathered_us,sent_us,cmd_us;..."
    header, *rows = text.split(";")
    mode, count = header.split("|", 1)
    records = []
    for row in rows:
        if not row:
            continue
        parts = [int(x) for x in row.split(",")]
        if len(parts) != 5:
            continue
        n, enter, gathered, sent, cmd = parts
        records.append(
            {
                "n": n,
                "enter_us": enter,
                "gathered_us": gathered,
                "sent_us": sent,
                "cmd_us": cmd,
            }
        )
    return mode, int(count), records


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = []
    cur_start, cur_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))
    return merged


def union_duration_us(intervals):
    return sum(end - start for start, end in merge_intervals(intervals))


def overlap_with_merged_us(merged, start, end):
    total = 0
    for a, b in merged:
        if b <= start:
            continue
        if a >= end:
            break
        total += min(end, b) - max(start, a)
    return max(0, total)


def analyze_run(run_meta, collector_payloads, lua_records):
    """Combine collector timestamps (per vehicle, per step) and Lua timestamps."""
    n_vehicles = run_meta["n_vehicles"]
    skip = run_meta["skip"]
    measure = run_meta["measure"]
    sync_mode = run_meta["sync_mode"]
    use_policy = run_meta["use_policy"]

    # Align Lua records to collector steps (both start at connect / first state).
    per_vehicle = []
    for i in range(n_vehicles):
        recs = collector_payloads[i]["records"]
        lua = lua_records[i]
        n = min(len(recs), len(lua), skip + measure)
        if n <= skip:
            raise RuntimeError(
                f"not enough steps collected for vehicle {i}: collector={len(recs)}, lua={len(lua)}"
            )
        per_vehicle.append((recs, lua, skip, n))

    # Measurement window indices are [skip, skip + measure), clipped to common length.
    max_measured = min(n - skip for _recs, _lua, skip, n in per_vehicle)
    if max_measured <= 0:
        raise RuntimeError("no measured steps available")
    indices = range(skip, skip + max_measured)

    # All Lua physics-blocked intervals across vehicles (merged, in us).
    all_lua_all = []
    for _recs, lua, _s, _n in per_vehicle:
        for lr in lua:
            all_lua_all.append((lr["enter_us"], lr["cmd_us"]))
    merged_all_lua = merge_intervals(all_lua_all)

    # --- collector metrics ---
    keys = [
        "collector_busy",
        "parse",
        "features",
        "policy",
        "send_action",
        "send_complete",
    ]
    values = {k: [] for k in keys}
    values["wait_before_state"] = []
    cycle_values = []
    sim_dt_values = []
    wait_others_values = []
    wait_sim_values = []
    lua_gather = []
    lua_send = []
    lua_block_wait = []
    lua_hook = []
    physics_blocked = []
    physics_running = []

    for j in indices:
        # Fleet-wide Lua block interval for this decision index (valid when all
        # vehicles are on the same global tick, i.e. global mode).
        enters = []
        cmds = []
        next_enters = []
        for i, (recs, lua, _s, _n) in enumerate(per_vehicle):
            lr = lua[j]
            enters.append(lr["enter_us"])
            cmds.append(lr["cmd_us"])
            if j + 1 < len(lua):
                next_enters.append(lua[j + 1]["enter_us"])
            lua_gather.append((lr["gathered_us"] - lr["enter_us"]) * 1e-3)
            lua_send.append((lr["sent_us"] - lr["gathered_us"]) * 1e-3)
            lua_block_wait.append((lr["cmd_us"] - lr["sent_us"]) * 1e-3)
            lua_hook.append((lr["cmd_us"] - lr["enter_us"]) * 1e-3)

            cr = recs[j]
            for k in keys:
                values[k].append(cr[k] * 1e3)
            # Waiting after step j until step j+1's state arrives.
            if j + 1 < len(recs) and j + 1 < len(lua):
                wait_state_ms = recs[j + 1]["wait_before_state"] * 1e3
                wait_start_us = lr["cmd_us"]
                wait_end_us = lua[j + 1]["enter_us"]
                wait_others_ms = overlap_with_merged_us(
                    merged_all_lua, wait_start_us, wait_end_us
                ) * 1e-3
            else:
                wait_state_ms = cr["wait_before_state"] * 1e3
                wait_others_ms = 0.0
            values["wait_before_state"].append(wait_state_ms)
            wait_others_values.append(wait_others_ms)
            wait_sim_values.append(max(0.0, wait_state_ms - wait_others_ms))

        if sync_mode == "global":
            physics_blocked.append((max(cmds) - min(enters)) * 1e-3)
            if next_enters:
                physics_running.append((min(next_enters) - max(cmds)) * 1e-3)

        # Per collector cycle time = time between state arrivals of consecutive steps.
        for recs, _lua, _s, _n in per_vehicle:
            if j + 1 < len(recs):
                cycle_values.append((recs[j + 1]["t_recv_done_ns"] - recs[j]["t_recv_done_ns"]) * 1e-9)
                sim_dt_values.append(recs[j + 1]["sim_time"] - recs[j]["sim_time"])

    # Global blocked union over the measured intervals (works for local too).
    all_lua_intervals = []
    for _recs, lua, _s, _n in per_vehicle:
        for j in indices:
            if j < len(lua):
                all_lua_intervals.append((lua[j]["enter_us"], lua[j]["cmd_us"]))
    union_blocked_s = union_duration_us(all_lua_intervals) * 1e-6

    # Wall span covered by measured window: from first measured arrival to the
    # arrival of the step after the window (or last send if unavailable).
    start_wall_ns = min(
        recs[indices.start]["t_recv_done_ns"] for recs, _lua, _s, _n in per_vehicle
    )
    end_candidates = []
    for recs, _lua, _s, n in per_vehicle:
        end_idx = min(indices.stop, len(recs) - 1)
        end_candidates.append(recs[end_idx]["t_complete_sent_ns"])
    end_wall_ns = max(end_candidates)
    wall_s = max((end_wall_ns - start_wall_ns) * 1e-9, 1e-9)

    mean_cycle = sum(cycle_values) / len(cycle_values) if cycle_values else 0.0
    mean_sim_dt = sum(sim_dt_values) / len(sim_dt_values) if sim_dt_values else 0.0
    sim_per_wall = (mean_sim_dt / mean_cycle) if mean_cycle > 0 else 0.0
    if sync_mode != "global":
        # cycle still measured but physics blocked must be expressed via union.
        pass

    def mean(key):
        v = values[key]
        return sum(v) / len(v) if v else 0.0

    def p95(key):
        return percentile(values[key], 0.95)

    # Aggregate blocked time per communication event (per collector decision).
    total_events = len(all_lua_intervals)
    blocked_per_event_ms = union_blocked_s * 1e3 / max(total_events, 1)

    summary = {
        "n_vehicles": n_vehicles,
        "use_policy": bool(use_policy),
        "sync_mode": sync_mode,
        "steps_total": run_meta["steps"],
        "steps_measured": max_measured,
        "skip": skip,
        "wall_s": wall_s,
        "sim_time_step_s": mean_sim_dt,
        "sim_per_wall": sim_per_wall,
        "cycle_ms": mean_cycle * 1e3,
        "cycle_p50_ms": percentile([v * 1e3 for v in cycle_values], 0.5),
        "collector_busy_ms": mean("collector_busy"),
        "collector_busy_p95_ms": p95("collector_busy"),
        "parse_ms": mean("parse"),
        "features_ms": mean("features"),
        "policy_ms": mean("policy"),
        "send_action_ms": mean("send_action"),
        "send_complete_ms": mean("send_complete"),
        "wait_state_ms": mean("wait_before_state"),
        "wait_state_p95_ms": p95("wait_before_state"),
        "wait_sim_ms": sum(wait_sim_values) / len(wait_sim_values),
        "wait_others_ms": sum(wait_others_values) / len(wait_others_values),
        "lua_gather_ms": sum(lua_gather) / len(lua_gather),
        "lua_send_state_ms": sum(lua_send) / len(lua_send),
        "lua_block_wait_ms": sum(lua_block_wait) / len(lua_block_wait),
        "lua_hook_total_ms": sum(lua_hook) / len(lua_hook),
        "physics_blocked_ms": (
            sum(physics_blocked) / len(physics_blocked) if physics_blocked else blocked_per_event_ms
        ),
        "physics_blocked_p50_ms": (
            percentile(physics_blocked, 0.5) if physics_blocked else float("nan")
        ),
        "physics_blocked_p95_ms": (
            percentile(physics_blocked, 0.95) if physics_blocked else float("nan")
        ),
        "physics_running_ms": (
            sum(physics_running) / len(physics_running) if physics_running else float("nan")
        ),
        "physics_blocked_union_ms_per_event": blocked_per_event_ms,
        "physics_blocked_fraction_wall": union_blocked_s / wall_s,
        "collector_active_fraction": (mean("collector_busy") / (mean_cycle * 1e3)) if mean_cycle > 0 else 0.0,
        "total_events": total_events,
        "lua_record_counts": [len(r) for r in lua_records],
    }
    return summary


# ---------------------------------------------------------------------------
# Benchmark orchestration
# ---------------------------------------------------------------------------
def parse_list(text: str) -> list[int]:
    return [int(x) for x in text.replace(" ", "").split(",") if x]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mcp-url", default="http://127.0.0.1:29292/mcp")
    parser.add_argument("--base-port", type=int, default=8478)
    parser.add_argument("--vehicles", default="1,2,4,6", help="comma-separated vehicle counts")
    parser.add_argument("--steps", type=int, default=100, help="measured communication steps per run")
    parser.add_argument("--skip", type=int, default=10, help="initial communication steps discarded")
    parser.add_argument("--policy", choices=["on", "off", "both"], default="both")
    parser.add_argument("--sync-mode", choices=["global", "local", "both"], default="both")
    parser.add_argument(
        "--fixed-action",
        type=int,
        default=3,
        help="action index sent when policy is off (default 3 = hold everything)",
    )
    parser.add_argument("--model", default="vivace")
    parser.add_argument("--config", default="driving_school")
    parser.add_argument(
        "--weights",
        default=None,
        help="path to weights1.torch (default: save/<run_name>/weights1.torch from config_copy)",
    )
    parser.add_argument("--save-dir", default=None, help="directory to write JSON/CSV results")
    parser.add_argument("--keep-vehicles", action="store_true", help="do not restore original vehicle count/positions")
    args = parser.parse_args()

    # Match train.py / infer.py: use a fresh copy of config.py for config_copy.
    shutil.copyfile(BASE_DIR / "config_files" / "config.py", BASE_DIR / "config_files" / "config_copy.py")

    from config_files import config_copy

    weights_path = Path(args.weights) if args.weights else BASE_DIR / "save" / config_copy.run_name / "weights1.torch"
    if not weights_path.exists():
        raise FileNotFoundError(f"weights not found: {weights_path}")

    vehicle_counts = parse_list(args.vehicles)
    max_vehicles = max(vehicle_counts)
    policy_modes = ["off", "on"] if args.policy == "both" else [args.policy]
    sync_modes = ["global", "local"] if args.sync_mode == "both" else [args.sync_mode]
    total_steps = args.skip + args.steps + 1  # +1 provides the next arrival for the last interval

    mcp = _mcp_client(args.mcp_url)
    if not Path(weights_path).exists():
        raise FileNotFoundError(weights_path)

    # Save initial scene so we can restore it at the end.
    initial_ids = mcp_vehicle_ids(mcp)
    if not initial_ids:
        raise RuntimeError("BeamNG has no spawned vehicle to use as a basis")
    initial_scene = {}
    for vid in initial_ids:
        try:
            raw = mcp.call_tool("get_position", id=vid)
            initial_scene[vid] = json.loads(raw)
        except Exception:
            initial_scene[vid] = None
    anchor_ids = set(initial_ids)

    ctx = mp.get_context("spawn")
    task_queues = [ctx.Queue() for _ in range(max_vehicles)]
    result_queues = [ctx.Queue() for _ in range(max_vehicles)]
    load_policy = "on" in policy_modes

    workers = []
    for i in range(max_vehicles):
        p = ctx.Process(
            target=collector_worker,
            args=(
                i,
                task_queues[i],
                result_queues[i],
                str(BASE_DIR),
                load_policy,
                str(weights_path),
                bool(config_copy.use_jit),
                args.fixed_action,
            ),
            daemon=True,
        )
        p.start()
        workers.append(p)

    def wait_worker_msg(q, timeout=60.0):
        return q.get(timeout=timeout)

    results = []
    out_dir = Path(args.save_dir) if args.save_dir else BASE_DIR / "temp"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "interface_benchmark_results.json"
    csv_path = out_dir / "interface_benchmark_results.csv"

    try:
        # Wait for all workers to finish initialising (network warmup included).
        print(f"Waiting for {max_vehicles} collector worker(s) to initialise...", flush=True)
        for i in range(max_vehicles):
            tag, idx, payload = wait_worker_msg(result_queues[i], timeout=120.0)
            if tag != "startup_ready":
                raise RuntimeError(f"worker {idx} startup failed: {payload}")

        run_plan = [
            (n, policy_mode, sync_mode)
            for n in vehicle_counts
            for policy_mode in policy_modes
            for sync_mode in sync_modes
        ]
        print(f"Runs: {len(run_plan)}; measured steps/run={args.steps}, skip={args.skip}", flush=True)

        for run_no, (n_vehicles, policy_mode, sync_mode) in enumerate(run_plan, 1):
            use_policy = policy_mode == "on"
            print(
                f"\n[{run_no}/{len(run_plan)}] vehicles={n_vehicles} policy={policy_mode} sync={sync_mode}",
                flush=True,
            )
            ids = ensure_vehicle_count(mcp, n_vehicles, args.model, args.config, anchor_ids)
            for i, vid in enumerate(ids):
                configure_vehicle(mcp, vid, i)

            mcp.call_tool("pause_physics")
            ensure_deterministic_physics(mcp)

            # Start listening sockets in the worker processes.
            for i in range(n_vehicles):
                task_queues[i].put(
                    {
                        "type": "run",
                        "port": args.base_port + i,
                        "steps": total_steps,
                        "use_policy": use_policy,
                        "fixed_action": args.fixed_action,
                    }
                )
            for i in range(n_vehicles):
                tag, idx, payload = wait_worker_msg(result_queues[i], timeout=20.0)
                if tag != "ready":
                    raise RuntimeError(f"worker {idx} not ready: {tag} {payload}")

            # Load the extension and connect each vehicle while physics is paused,
            # so every vehicle computes the same next global sync step.
            for i, vid in enumerate(ids):
                port = args.base_port + i
                if sync_mode == "local":
                    offset = int(i * SYNC_PERIOD / n_vehicles)
                else:
                    offset = 0
                code = f"""
local ok, err = pcall(function()
  if extensions.isExtensionLoaded('linesightVehicle') then
    extensions.unload('linesightVehicle')
  end
  extensions.load('linesightVehicle')
  local ext = _G['linesightVehicle'] or extensions['linesightVehicle']
  if ext == nil then error("extension module 'linesightVehicle' not found after load") end
  if ext.startBenchmark == nil then error("installed linesightVehicle.lua has no benchmark hooks") end
  ext.startBenchmark({total_steps})
  local connected, cerr = ext.connect({port})
  if not connected then error("connect() failed: " .. tostring(cerr)) end
  if ext.setSyncMode ~= nil then ext.setSyncMode('{sync_mode}', {offset}) end
end)
return tostring(ok) .. ' ' .. tostring(err)
"""
                mcp.run_vehicle_lua(vid, code)

            for i in range(n_vehicles):
                tag, idx, payload = wait_worker_msg(result_queues[i], timeout=30.0)
                if tag != "connected":
                    raise RuntimeError(f"worker {idx} not connected: {tag} {payload}")

            # Verify physics is still deterministic before every run.
            sim_state = json.loads(mcp.call_tool("get_simulation_state"))
            if not sim_state.get("deterministic"):
                raise RuntimeError(f"deterministic physics disabled: {sim_state}")

            run_wall_start = time.perf_counter()
            for i in range(n_vehicles):
                task_queues[i].put("go")
            mcp.call_tool("resume_physics")

            payloads = []
            for i in range(n_vehicles):
                tag, idx, payload = wait_worker_msg(result_queues[i], timeout=120.0)
                if tag != "data":
                    raise RuntimeError(f"worker {idx} failed: {tag} {payload}")
                if payload.get("error"):
                    raise RuntimeError(f"worker {idx} error: {payload['error']}")
                if payload["steps"] != total_steps:
                    raise RuntimeError(
                        f"worker {idx} collected {payload['steps']} / {total_steps} steps"
                    )
                payloads.append(payload)
            run_wall = time.perf_counter() - run_wall_start

            # Disconnect and read Lua-side timing data.
            lua_records_all = []
            for vid in ids:
                code = (
                    "local ext = _G['linesightVehicle'] or extensions['linesightVehicle']; "
                    "if ext == nil then return '__BENCH_BEGIN__MISSING__BENCH_END__' end; "
                    "return '__BENCH_BEGIN__' .. ext.dumpBenchmark() .. '__BENCH_END__'"
                )
                try:
                    value = run_vehicle_lua_sync(mcp, vid, code, marker="__BENCH_BEGIN__", timeout=5.0)
                    body = value.split("__BENCH_BEGIN__", 1)[1].split("__BENCH_END__", 1)[0]
                    _mode, _count, records = parse_lua_dump(body)
                except Exception as exc:  # noqa: BLE001
                    print(f"  warning: could not read Lua timings for vehicle {vid}: {exc}", flush=True)
                    records = []
                lua_records_all.append(records)

                cleanup_code = (
                    "pcall(function() local ext = _G['linesightVehicle'] or extensions['linesightVehicle']; "
                    "if ext and ext.disconnect then ext.disconnect() end; "
                    "if extensions.isExtensionLoaded('linesightVehicle') then extensions.unload('linesightVehicle') end end); "
                    "return 'ok'"
                )
                mcp.run_vehicle_lua(vid, cleanup_code)

            meta = {
                "n_vehicles": n_vehicles,
                "use_policy": use_policy,
                "sync_mode": sync_mode,
                "steps": total_steps,
                "skip": args.skip,
                "measure": args.steps,
                "run_wall_s": run_wall,
            }
            summary = analyze_run(meta, payloads, lua_records_all)
            summary["run_wall_measured_s"] = run_wall
            summary["lua_records_available"] = [len(r) for r in lua_records_all]
            results.append(summary)
            # Persist after every run in case a later run fails.
            json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            _write_csv(csv_path, results)

            print(
                "  "
                f"cycle={summary['cycle_ms']:.2f}ms "
                f"busy={summary['collector_busy_ms']:.2f}ms "
                f"(feature={summary['features_ms']:.2f} policy={summary['policy_ms']:.2f}) "
                f"wait_state={summary['wait_state_ms']:.2f}ms "
                f"blocked={summary['physics_blocked_ms']:.2f}ms "
                f"sim/wall={summary['sim_per_wall']:.3f}",
                flush=True,
            )

        _print_report(results)
        print(f"\nSaved: {json_path}\nSaved: {csv_path}")

    finally:
        # Stop workers.
        for q in task_queues:
            try:
                q.put(None)
            except Exception:
                pass
        for p in workers:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()

        # Restore the scene as best as possible.
        try:
            mcp.call_tool("resume_physics")
        except Exception:
            pass
        try:
            ids = mcp_vehicle_ids(mcp)
            for vid in ids:
                cleanup_code = (
                    "pcall(function() local ext = _G['linesightVehicle'] or extensions['linesightVehicle']; "
                    "if ext and ext.disconnect then ext.disconnect() end; "
                    "if extensions.isExtensionLoaded('linesightVehicle') then extensions.unload('linesightVehicle') end end); "
                    "return 'ok'"
                )
                mcp.run_vehicle_lua(vid, cleanup_code)
            if not args.keep_vehicles:
                for vid in list(ids):
                    if vid not in initial_ids:
                        try:
                            mcp.call_tool("remove_vehicle", id=vid)
                        except Exception:
                            pass
                for vid, pos_data in initial_scene.items():
                    if not pos_data:
                        continue
                    try:
                        if "pos" in pos_data:
                            args_pos = {"x": pos_data["pos"]["x"], "y": pos_data["pos"]["y"], "z": pos_data["pos"]["z"]}
                            if "rot" in pos_data:
                                args_pos["rot"] = pos_data["rot"]
                            mcp.call_tool("set_position", id=vid, pos=args_pos)
                    except Exception:
                        pass
        except Exception as exc:  # noqa: BLE001
            print(f"warning: cleanup incomplete: {exc}", flush=True)


def _write_csv(path: Path, results):
    if not results:
        return
    fields = list(results[0].keys())
    # Flatten list fields into strings.
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            flat = {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()}
            writer.writerow(flat)


def _print_report(results):
    headers = [
        "N",
        "policy",
        "sync",
        "cycle",
        "busy",
        "feat",
        "policy_t",
        "send",
        "wait_st",
        "wait_sim",
        "wait_oth",
        "blocked",
        "run_ms",
        "sim/wall",
        "blk%",
    ]
    print("\n" + "=" * 120)
    print("Interface benchmark summary (all times in ms per communication step unless noted)")
    print("=" * 120)
    print(
        f"{'N':>2} {'policy':>6} {'sync':>6} "
        f"{'cycle':>7} {'busy':>6} {'feat':>6} {'pol':>6} {'send':>6} "
        f"{'wait_st':>7} {'w_sim':>6} {'w_oth':>6} {'blocked':>7} {'run':>6} {'sim/w':>6} {'blk%':>5}"
    )
    for r in results:
        send = r["send_action_ms"] + r["send_complete_ms"]
        run = float("nan") if r["physics_running_ms"] != r["physics_running_ms"] else r["physics_running_ms"]
        print(
            f"{r['n_vehicles']:>2} {('on' if r['use_policy'] else 'off'):>6} {r['sync_mode']:>6} "
            f"{r['cycle_ms']:>7.2f} {r['collector_busy_ms']:>6.2f} {r['features_ms']:>6.2f} "
            f"{r['policy_ms']:>6.2f} {send:>6.2f} "
            f"{r['wait_state_ms']:>7.2f} {r['wait_sim_ms']:>6.2f} {r['wait_others_ms']:>6.2f} "
            f"{r['physics_blocked_ms']:>7.2f} {run:>6.2f} {r['sim_per_wall']:>6.3f} "
            f"{100.0 * r['physics_blocked_fraction_wall']:>5.1f}"
        )
    print("  busy      = collector active time (state decode + features + policy + sends)")
    print("  wait_st   = collector wait from sending STEP_COMPLETE to next state arrival")
    print("  w_oth     = part of wait_st while physics is still blocked by other collectors")
    print("  w_sim     = wait_st - w_oth (waiting for physics / next state)")
    print("  blocked   = fleet-wide physics blocked time per communication step (global sync)")
    print("  run       = physics running time between decision ticks (global sync)")
    print("  blk%      = fraction of measured wall time physics is blocked (union of Lua hooks)")
    print("  sim/wall  = simulated time advanced per wall-clock second")


if __name__ == "__main__":
    main()
