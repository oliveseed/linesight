"""
Vehicle instance manager for BNG rollouts.

One collector process owns one VehicleInterface (one vehicle). After the
interface is connected, the game is assumed ready — no window/UI/map handling.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import numpy.typing as npt

from config_files import config_copy
from trackmania_rl.bng_trajectory import (
    make_virtual_checkpoints,
    get_vcp_centers_from_file,
    update_current_zone_idx,
)
from trackmania_rl.tmi_interaction.bngpy_interface import VehicleInterface
from trackmania_rl.multiprocess.shared_vehicle_state import STATE_DIM, ZONE_IDX_COLUMN
from trackmania_rl.tmi_interaction.other_vehicles import (
    OtherVehicleTracker,
    any_vehicle_overlap,
    build_other_vehicle_features,
    get_other_vehicle_input_counts,
)
from trackmania_rl import contact_materials


class GameInstanceManager:
    """Manages one BNG vehicle connection and runs rollouts for the collector."""

    def __init__(
        self,
        game_spawning_lock,
        # running_speed=1,
        # run_steps_per_action=1,
        max_overall_duration_ms=2000,
        max_minirace_duration_ms=2000,
        tmi_port=None,
        vehicle_states=None,
    ):
        self.iface = None
        # self.running_speed = running_speed
        # self.run_steps_per_action = run_steps_per_action
        self.max_overall_duration_ms = max_overall_duration_ms
        self.max_minirace_duration_ms = max_minirace_duration_ms
        self.tmi_port = tmi_port
        self.game_spawning_lock = game_spawning_lock
        self.last_rollout_crashed = False
        self.last_rollout_ignored_other_vehicles = False
        self.last_ghost_trajectory = np.empty((0, STATE_DIM), dtype=np.float32)
        self.vehicle_states = vehicle_states
        self.other_vehicle_states = None
        other_total, other_front, other_behind = get_other_vehicle_input_counts(config_copy)
        self._other_vehicle_tracker = OtherVehicleTracker(
            other_total,
            n_front=other_front,
            n_behind=other_behind,
        )
        self._fake_vehicle_proc = None
        self._base_dir = Path(__file__).resolve().parents[2]

    def ensure_vehicle_connected(self):
        """Bind VehicleInterface and launch a fake vehicle client if needed."""
        if self.iface is not None:
            return

        result = {}
        error = {}

        def _accept():
            try:
                result["iface"] = VehicleInterface(self.tmi_port)
            except Exception as exc:  # noqa: BLE001 — surface to parent thread
                error["exc"] = exc

        # VehicleInterface blocks in accept(); start listener, then spawn client.
        accept_thread = threading.Thread(target=_accept, daemon=True)
        accept_thread.start()

        # Give the server socket a moment to bind+listen before the client connects.
        time.sleep(0.15)
        # self._launch_fake_vehicle()

        accept_thread.join(timeout=config_copy.tmi_protection_timeout_s)
        if accept_thread.is_alive():
            raise TimeoutError(f"Timed out waiting for vehicle on port {self.tmi_port}")
        if "exc" in error:
            raise error["exc"]
        self.iface = result["iface"]
        print(f"Vehicle connected on port {self.tmi_port}")

    def _launch_fake_vehicle(self):
        """Start bng_test_fake_vehicle.py as the stand-in for a real BNG vehicle."""
        if self._fake_vehicle_proc is not None and self._fake_vehicle_proc.poll() is None:
            return
        fake_vehicle_script = self._base_dir / "bng_test_fake_vehicle.py"
        with self.game_spawning_lock:
            self._fake_vehicle_proc = subprocess.Popen(
                [sys.executable, str(fake_vehicle_script), "-p", str(self.tmi_port)],
                cwd=str(self._base_dir),
            )

    def request_inputs(self, action_idx: int):
        action = config_copy.inputs[action_idx]
        self.iface.send_action(
            left=bool(action["left"]),
            right=bool(action["right"]),
            center=bool(action["center"]),
            throttle=bool(action["increase_throttle"]),
            brake=bool(action["increase_brake"]),
            reset_throttle=bool(action["reset_throttle"]),
            reset_brake=bool(action["reset_brake"]),
            # throttle=bool(action["accelerate"]),
            # brake=bool(action["brake"]),
            # reset_throttle=False,
            # reset_brake=False,
        )

    def _blank_frame(self) -> npt.NDArray:
        # Placeholder image so the conv head stays in the graph for later re-use.
        # When the policy is visionless, keep it tiny: frames are stored in the
        # replay buffer and sent between processes, so a real H x W image is waste.
        if not config_copy.use_vision:
            return np.zeros((1, 1, 1), dtype=np.uint8)
        return np.zeros((1, config_copy.H_downsized, config_copy.W_downsized), dtype=np.uint8)

    def _orientation_matrix(self, state: Dict) -> npt.NDArray:
        """World-to-car rotation: rows are right, forward, up in world coords.

        BNG is z-up. Columns of R map car-frame basis to world; R.T maps world→car.
        The (right, forward, up) order matches float_inputs_mean/std: the second
        component is the driving direction and the third component is vertical.
        """
        right = np.asarray(state["right_vector"], dtype=np.float32)
        forward = np.asarray(state["forward_vector"], dtype=np.float32)
        up = np.asarray(state["up_vector"], dtype=np.float32)
        return np.column_stack((right, forward, up)).astype(np.float32)

    def _reset_to_zone(self, zone_centers, zone_idx):
        target_zone, next_zone = zone_centers[zone_idx], zone_centers[zone_idx+1]
        d = next_zone - target_zone
        d /= np.linalg.norm(d)
        dx, dy, dz = d
        angle = -np.arctan2(dx, -dy)
        self.iface.reset_and_teleport(list(target_zone), [0, 0, angle])

    def _other_agent_zone_indices(self) -> list[int]:
        if self.vehicle_states is None:
            return []
        rows = np.asarray(self.vehicle_states.read_others_full(), dtype=np.float32)
        if rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] <= ZONE_IDX_COLUMN:
            return []
        zones = []
        for row in rows:
            required_columns = min(rows.shape[1], ZONE_IDX_COLUMN + 3)
            if not np.all(np.isfinite(row[:required_columns])):
                continue
            zones.append(int(round(float(row[ZONE_IDX_COLUMN]))))
        return zones

    def _choose_rollout_start_zone(
        self,
        first_zone_idx: int,
        finish_idx: int,
        ignore_other_vehicles: bool = False,
    ) -> tuple[int, bool, bool]:
        """Return (start_zone_idx, started_at_beginning, started_at_random_zone)."""
        max_start_zone_exclusive = finish_idx - 40
        roll = np.random.rand()
        if roll < config_copy.probability_to_start_at_beginning:
            return first_zone_idx, True, False
        if roll < config_copy.probability_to_start_at_beginning + config_copy.probability_to_start_at_random_zone:
            return int(np.random.randint(first_zone_idx, max_start_zone_exclusive)), False, True

        other_zones = [] if ignore_other_vehicles else self._other_agent_zone_indices()
        if other_zones:
            anchor_zone = other_zones[int(np.random.randint(len(other_zones)))]
            start_zone = anchor_zone + int(config_copy.start_ahead_of_agent_zones)
            return int(np.clip(start_zone, first_zone_idx, max_start_zone_exclusive - 1)), False, False

        # No other active agent is available (e.g. the first rollout or a
        # single-collector run): fall back to a uniformly random start zone.
        return int(np.random.randint(first_zone_idx, max_start_zone_exclusive)), False, True

    def _build_float_inputs(
        self,
        state: Dict,
        current_zone_idx: int,
        zone_centers: npt.NDArray,
        distance_to_centerline: float,
        distance_since_track_begin: float,
        distance_from_start_track_to_prev_zone_transition: npt.NDArray,
        rollout_results: Dict,
        other_vehicle_features: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """Build the float feature vector.

        Layout mirrors the original Trackmania features so buffer_management
        hard-coded indices (velocity @ 56:59, current VCP @ 62:65, …) stay valid.
        Missing sensors are filled with placeholders for easy later restoration.
        The trailing block contains zero-padded in-range other-vehicle states.
        """
        position = np.asarray(state["position"], dtype=np.float32)
        velocity = np.asarray(state["velocity"], dtype=np.float32)
        angular_velocity = np.asarray(state["angular_velocity"], dtype=np.float32)
        R = self._orientation_matrix(state)  # car→world
        R_inv = R.T  # world→car

        if other_vehicle_features is None:
            other_total, other_front, other_behind = get_other_vehicle_input_counts(config_copy)
            other_vehicle_features = build_other_vehicle_features(
                self.other_vehicle_states,
                position,
                velocity,
                R_inv,
                current_zone_idx,
                other_total,
                config_copy.other_vehicle_zone_range,
                n_front=other_front,
                n_behind=other_behind,
            )
        else:
            other_vehicle_features = np.asarray(other_vehicle_features, dtype=np.float32)

        state_zone_center_coordinates_in_car_reference_system = R_inv.dot(
            (
                zone_centers[
                    current_zone_idx : current_zone_idx
                    + config_copy.one_every_n_zone_centers_in_inputs
                    * config_copy.n_zone_centers_in_inputs : config_copy.one_every_n_zone_centers_in_inputs,
                    :,
                ]
                - position
            ).T
        ).T  # (n_zone_centers_in_inputs, 3)

        # World up (z-up) expressed in the car frame — analogous to TM's y-up map vector.
        state_y_map_vector_in_car_reference_system = R_inv.dot(np.array([0.0, 0.0, 1.0], dtype=np.float32))
        state_car_velocity_in_car_reference_system = R_inv.dot(velocity)
        state_car_angular_velocity_in_car_reference_system = R_inv.dot(angular_velocity)

        # list containing n_prev_actions_in_inputs dicts, each being an action from the inputs_list
        previous_actions = [
            config_copy.inputs[rollout_results["actions"][k] if k >= 0 else config_copy.action_forward_idx]
            for k in range(len(rollout_results["actions"]) - config_copy.n_prev_actions_in_inputs, len(rollout_results["actions"]))
        ]
        
        # Map available BNG signals into the gear/wheels block; pad the rest.
        slip = np.asarray(state["slips"], dtype=np.float32)
        downforce = np.asarray(state["downforces"], dtype=np.float32) / (1536 * 9.81) # hard coded car weight
        braketemps = np.asarray(state["braketemps"], dtype=np.float32)
        wheel_contact_types = np.asarray([
            i == contact_materials.physics_behavior_fromint[whl]
            for whl in state["materials"]
            for i in range(config_copy.n_contact_material_physics_behavior_types)
        ], dtype=np.float32)

        sim_state_car_gear_and_wheels = np.concatenate(
            [
                np.array(
                    [
                        float(state['throttle']),
                        float(state['brake']),
                        float(state['steering']),
                        min(config_copy.damage_tolerance, float(state['damage_overall'])),
                    ], 
                    dtype=np.float32,
                ),
                slip,
                # ground_contact,
                downforce,
                np.array(
                    [
                        0.0,  # gearbox_state placeholder
                        float(state["gear"]),
                        float(state["rpm"]),
                        np.max(braketemps), #0.0,  # gearbox counter placeholder
                    ],
                    dtype=np.float32,
                ),
                wheel_contact_types,
            ]
        )

        # finish_distance = distance_from_start_track_to_prev_zone_transition[
        #     len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
        #     if len(distance_from_start_track_to_prev_zone_transition)
        #     > len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map - 1
        #     else -1
        # ]
        # The distance array is indexed by zone transition; use finish_idx-aligned value.
        # finish_zone = len(zone_centers) - config_copy.n_zone_centers_extrapolate_after_end_of_map
        # finish_distance = distance_from_start_track_to_prev_zone_transition[
        #     min(finish_zone - 1, len(distance_from_start_track_to_prev_zone_transition) - 1)
        # ]

        # is_freewheeling = 1.0 if state["throttle"] <= 0.0 and state["brake"] <= 0.0 else 0.0

        floats = np.hstack(
            (
                0,  # temporal mini-race feature, filled later in buffer_collate_function
                np.array(
                    [
                        previous_action[input_str]
                        for previous_action in previous_actions
                        for input_str in ["increase_throttle", "increase_brake", "left", "right", "center"]
                    ],
                    dtype=np.float32,
                ),
                sim_state_car_gear_and_wheels.ravel(),
                state_car_angular_velocity_in_car_reference_system.ravel(),
                state_car_velocity_in_car_reference_system.ravel(),
                state_y_map_vector_in_car_reference_system.ravel(),
                state_zone_center_coordinates_in_car_reference_system.ravel(),
                # min(
                #     config_copy.margin_to_announce_finish_meters,
                #     finish_distance - distance_since_track_begin,
                # ),
                0,
                distance_to_centerline,#is_freewheeling,
                other_vehicle_features.ravel(),
            )
        ).astype(np.float32)
        assert floats.size == config_copy.float_input_dim
        return floats

    def _meters_along_centerline(
        self,
        position: npt.NDArray,
        current_zone_idx: int,
        zone_transitions: npt.NDArray,
        distance_between_zone_transitions: npt.NDArray,
        distance_from_start_track_to_prev_zone_transition: npt.NDArray,
        normalized_vector_along_track_axis: npt.NDArray,
    ) -> float:
        seg_idx = current_zone_idx - 1
        seg_idx = int(np.clip(seg_idx, 0, len(distance_between_zone_transitions) - 1))
        meters_in_current_zone = np.clip(
            (position - zone_transitions[seg_idx]).dot(normalized_vector_along_track_axis[seg_idx]),
            0,
            distance_between_zone_transitions[seg_idx],
        )
        return float(distance_from_start_track_to_prev_zone_transition[seg_idx] + meters_in_current_zone)

    def _point_to_segment_distance(self, position: npt.NDArray, start: npt.NDArray, end: npt.NDArray) -> float:
        """Minimum Euclidean distance from `position` to the segment [start, end]."""
        position = np.asarray(position, dtype=np.float32)
        start = np.asarray(start, dtype=np.float32)
        end = np.asarray(end, dtype=np.float32)
        segment = end - start
        segment_length_sq = float(segment.dot(segment))
        if segment_length_sq <= 1e-12:
            return float(np.linalg.norm(position - start))
        t = float((position - start).dot(segment)) / segment_length_sq
        t = min(1.0, max(0.0, t))
        closest_point = start + t * segment
        return float(np.linalg.norm(position - closest_point))

    def _distance_to_centerline(self, position: npt.NDArray, current_zone_idx: int, zone_centers: npt.NDArray) -> float:
        """Signed lateral distance from the vehicle position to the centerline.

        Intended to be called right after `update_current_zone_idx` has advanced
        or retreated `current_zone_idx`. That index is assumed to be the VCP that
        lies closest to the vehicle, so the centerline segment the vehicle is on
        is either the one between the current and the next zone, or the one
        between the previous and the current zone. The segment with the smaller
        distance to the vehicle is the one being traveled on.

        Returns a signed lateral offset from the centerline: negative or
        positive depending on which side of the track the vehicle is on, relative
        to the direction of travel. Only the lateral component is considered; the
        vertical (z) component of the offset does not matter.
        """
        centers = np.asarray(zone_centers, dtype=np.float32)
        seg_idx = int(np.clip(current_zone_idx, 0, len(centers) - 2))
        distance_to_next_segment = self._point_to_segment_distance(position, centers[seg_idx], centers[seg_idx + 1])
        distance_to_previous_segment = (
            self._point_to_segment_distance(position, centers[seg_idx - 1], centers[seg_idx]) if seg_idx > 0 else float("inf")
        )
        if distance_to_previous_segment <= distance_to_next_segment:
            start, end = centers[seg_idx - 1], centers[seg_idx]
        else:
            start, end = centers[seg_idx], centers[seg_idx + 1]
        return self._signed_lateral_distance(position, start, end)

    def _signed_lateral_distance(self, position: npt.NDArray, start: npt.NDArray, end: npt.NDArray) -> float:
        """Signed lateral offset of `position` from the segment start-end.

        The sign is positive or negative depending on which side of the track the
        vehicle is on, relative to the direction of travel. Only the lateral
        component is returned; the vertical (z) offset does not matter.
        """
        start = np.asarray(start, dtype=np.float32)
        end = np.asarray(end, dtype=np.float32)
        segment = end - start
        length = float(np.linalg.norm(segment))
        if length <= 1e-12:
            return 0.0
        direction = segment / length
        lateral_normal = np.cross(direction, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        lateral_normal = lateral_normal / np.linalg.norm(lateral_normal)
        return float(np.dot(np.asarray(position, dtype=np.float32) - start, lateral_normal))

    def rollout(
        self,
        exploration_policy: Callable,
        zone_centers: npt.NDArray,
        update_network: Callable,
        on_state: Callable | None = None,
        ignore_other_vehicles: bool = False,
        record_ghost_trajectory: bool = False,
    ):
        finish_idx = len(zone_centers) - 1 - config_copy.n_zone_centers_extrapolate_after_end_of_map
        first_zone_idx = config_copy.n_zone_centers_extrapolate_before_start_of_map
        vcp = make_virtual_checkpoints(zone_centers, finish_idx)
        zone_transitions = vcp.zone_transitions
        distance_between_zone_transitions = vcp.distance_between_zone_transitions
        distance_from_start_track_to_prev_zone_transition = vcp.distance_from_start_track_to_prev_zone_transition
        normalized_vector_along_track_axis = vcp.normalized_vector_along_track_axis

        self.ensure_vehicle_connected()

        end_race_stats = {
            "cp_time_ms": [0],
            "instrumentation__answer_normal_step": 0,
            "instrumentation__answer_action_step": 0,
            "instrumentation__between_run_steps": 0,
            "instrumentation__grab_frame": 0,
            "instrumentation__convert_frame": 0,
            "instrumentation__grab_floats": 0,
            "instrumentation__exploration_policy": 0,
            "instrumentation__request_inputs_and_speed": 0,
            "tmi_protection_cutoff": False,
        }

        rollout_results = {
            "current_zone_idx": [],
            "frames": [],
            "input_w": [],
            "actions": [],
            "action_was_greedy": [],
            "car_gear_and_wheels": [],
            "q_values": [],
            "meters_advanced_along_centerline": [],
            "state_float": [],
            "damages": [],
            "tires_skid": [],
            "wheels_off_track": [],
            "throttle": [],
            "brake": [],
            "brake_temperature": [],
            "other_vehicles_mean_advancement": [],
            "other_vehicles_advancement_count": [],
            "other_vehicles_in_range_count": [],
            "overlaps_other_vehicle": [],
            "furthest_zone_idx": 0,
        }

        start_zone_idx, is_start_at_beginning, is_start_at_random_zone = self._choose_rollout_start_zone(
            first_zone_idx,
            finish_idx,
            ignore_other_vehicles=ignore_other_vehicles,
        )
        end_race_stats["is_start_at_beginning"] = is_start_at_beginning
        end_race_stats["is_start_at_random_zone"] = is_start_at_random_zone
        # Only blind rollouts that started at a random zone may become ghosts.
        record_ghost_trajectory = bool(record_ghost_trajectory and is_start_at_random_zone)
        other_total, other_front, other_behind = get_other_vehicle_input_counts(config_copy)
        
        self.last_rollout_crashed = False
        self.last_rollout_ignored_other_vehicles = bool(ignore_other_vehicles)
        self.last_ghost_trajectory = np.empty((0, STATE_DIM), dtype=np.float32)
        ghost_slot_history = []
        self._other_vehicle_tracker.reset()
        current_zone_idx = start_zone_idx#first_zone_idx
        last_progress_improvement_ms = 0
        n_th_action_we_compute = 0
        race_time_ms = 0
        ms_per_physics_step = config_copy.ms_per_tm_engine_step

        try:
            # Reset puts the vehicle at the start and clears its timers/state.
            # self.iface.reset()
            self._reset_to_zone(zone_centers, start_zone_idx)
            self.iface.step_complete()
            print(f"[NEW ROLLOUT] Vehicle {self.tmi_port} reset to zone {current_zone_idx}")

            # TODO: fix the reset bug to avoid having to do this
            _state = self.iface.get_state()
            self.iface.step_complete()
            # print("initial state", _state)

            state = self.iface.get_state()
            race_time_ms = int(round(float(state["sim_time"]) * 1000))

            print("initial state 2", state)

            this_rollout_is_finished = False
            while not this_rollout_is_finished:
                if n_th_action_we_compute > 0 and n_th_action_we_compute % config_copy.update_inference_network_every_n_actions == 0:
                    if update_network is not None:
                        update_network()

                position = np.asarray(state["position"], dtype=np.float32)
                current_zone_idx = update_current_zone_idx(
                    current_zone_idx,
                    zone_centers,
                    position,
                    config_copy.max_allowable_distance_to_virtual_checkpoint,
                    start_zone_idx,#first_zone_idx,
                    finish_idx,
                )

                # print("progress", current_zone_idx, rollout_results['furthest_zone_idx'], race_time_ms)
                if current_zone_idx > rollout_results["furthest_zone_idx"]:
                    last_progress_improvement_ms = race_time_ms
                    rollout_results["furthest_zone_idx"] = current_zone_idx

                distance_to_centerline = self._distance_to_centerline(position, current_zone_idx, zone_centers)
                
                distance_since_track_begin = self._meters_along_centerline(
                    position,
                    current_zone_idx,
                    zone_transitions,
                    distance_between_zone_transitions,
                    distance_from_start_track_to_prev_zone_transition,
                    normalized_vector_along_track_axis,
                )

                velocity = np.asarray(state["velocity"], dtype=np.float32)
                forward = np.asarray(state["forward_vector"], dtype=np.float32)
                wheels_off_track = [whl in contact_materials.forbidden_materials for whl in state["materials"]]
                if self.vehicle_states is not None:
                    self.vehicle_states.publish(
                        position,
                        velocity,
                        zone_idx=current_zone_idx,
                        distance_along_centerline=distance_since_track_begin,
                        sim_time=float(state["sim_time"]),
                        off_track=any(wheels_off_track),
                        forward=forward,
                    )
                    if record_ghost_trajectory:
                        ghost_slot_history.append(self.vehicle_states.read_own_full())
                    if ignore_other_vehicles:
                        self.other_vehicle_states = None
                    else:
                        self.other_vehicle_states = self.vehicle_states.read_others_full()
                else:
                    self.other_vehicle_states = None

                observed_other_states = None if ignore_other_vehicles else self.other_vehicle_states
                overlaps_other_vehicle = (
                    False
                    if observed_other_states is None
                    else any_vehicle_overlap(
                        position,
                        forward,
                        observed_other_states,
                        config_copy.vehicle_length,
                        config_copy.vehicle_width,
                    )
                )

                R_inv = self._orientation_matrix(state).T
                other_obs = self._other_vehicle_tracker.observe(
                    observed_other_states,
                    position,
                    velocity,
                    R_inv,
                    current_zone_idx,
                    float(state["sim_time"]),
                    config_copy.other_vehicle_zone_range,
                    n_front=other_front,
                    n_behind=other_behind,
                )

                pc_floats = time.perf_counter_ns()
                floats = self._build_float_inputs(
                    state,
                    current_zone_idx,
                    zone_centers,
                    distance_to_centerline,
                    distance_since_track_begin,
                    distance_from_start_track_to_prev_zone_transition,
                    rollout_results,
                    other_vehicle_features=other_obs.features,
                )
                end_race_stats["instrumentation__grab_floats"] += time.perf_counter_ns() - pc_floats

                frame = self._blank_frame()
                # frame = self.iface.get_visual_input(vis_type="depth")

                # Finished the race (reached final real VCP).
                if current_zone_idx >= finish_idx:
                    end_race_stats["race_finished"] = True
                    end_race_stats["race_time"] = race_time_ms
                    end_race_stats["race_time_for_ratio"] = max(race_time_ms, 1)
                    rollout_results["race_time"] = race_time_ms
                    rollout_results["current_zone_idx"].append(finish_idx)
                    rollout_results["frames"].append(np.nan)
                    rollout_results["input_w"].append(np.nan)
                    rollout_results["actions"].append(np.nan)
                    rollout_results["action_was_greedy"].append(np.nan)
                    rollout_results["car_gear_and_wheels"].append(np.nan)
                    rollout_results["meters_advanced_along_centerline"].append(
                        distance_from_start_track_to_prev_zone_transition[
                            min(finish_idx - 1, len(distance_from_start_track_to_prev_zone_transition) - 1)
                        ]
                    )
                    rollout_results["damages"].append(state["damage_overall"])
                    rollout_results["tires_skid"].append(max(state["slips"]))
                    rollout_results["wheels_off_track"].append(sum(wheels_off_track))
                    rollout_results["throttle"].append(float(state["throttle"]))
                    rollout_results["brake"].append(float(state["brake"]))
                    rollout_results["brake_temperature"].append(float(max(state["braketemps"])))
                    rollout_results["other_vehicles_mean_advancement"].append(other_obs.mean_advancement)
                    rollout_results["other_vehicles_advancement_count"].append(other_obs.advancement_count)
                    rollout_results["other_vehicles_in_range_count"].append(other_obs.in_range_count)
                    rollout_results["overlaps_other_vehicle"].append(overlaps_other_vehicle)
                    this_rollout_is_finished = True
                    print(f"[TRUNCATION] vehicle {self.tmi_port} reached the finish")
                    break

                # Failed to finish in time / no progress.
                if race_time_ms > self.max_overall_duration_ms or race_time_ms > last_progress_improvement_ms + self.max_minirace_duration_ms:
                    end_race_stats["race_finished"] = False
                    end_race_stats["race_time"] = config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms
                    end_race_stats["race_time_for_ratio"] = max(race_time_ms, 1)
                    rollout_results["damages"][-1] += config_copy.damage_tolerance
                    this_rollout_is_finished = True
                    print(f"[TRUNCATION] vehicle {self.tmi_port} timed out at zone {current_zone_idx}")
                    break

                # Vehicle got too damaged
                if state["damage_overall"] >= config_copy.damage_tolerance:
                # if sum(1 for damage in rollout_results["damages"] if damage >= config_copy.damage_tolerance) >= config_copy.temporal_mini_race_duration_actions:
                    # print("max damage exceeded and timeout reached")
                    end_race_stats["race_finished"] = False
                    end_race_stats["race_time"] = config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms
                    end_race_stats["race_time_for_ratio"] = max(race_time_ms, 1)
                    rollout_results["damages"][-1] = state["damage_overall"] # overwrite last actual damage level
                    this_rollout_is_finished = True
                    print(f"[TRUNCATION] vehicle {self.tmi_port} crashed at zone {current_zone_idx} {state['damage_overall']}")
                    break

                pc_policy = time.perf_counter_ns()
                (
                    action_idx,
                    action_was_greedy,
                    q_value,
                    q_values,
                ) = exploration_policy(frame, floats)
                # print("floats", floats)
                # print("norm floats", (floats - config_copy.float_inputs_mean) / config_copy.float_inputs_std)
                end_race_stats["instrumentation__exploration_policy"] += time.perf_counter_ns() - pc_policy

                if n_th_action_we_compute == 0:
                    end_race_stats["value_starting_frame"] = q_value
                    for i, val in enumerate(np.nditer(q_values)):
                        end_race_stats[f"q_value_{i}_starting_frame"] = val

                rollout_results["current_zone_idx"].append(current_zone_idx)
                rollout_results["frames"].append(frame)
                rollout_results["input_w"].append(config_copy.inputs[action_idx]["increase_throttle"])
                # rollout_results["input_w"].append(config_copy.inputs[action_idx]["accelerate"])
                rollout_results["actions"].append(action_idx)
                rollout_results["action_was_greedy"].append(action_was_greedy)
                rollout_results["car_gear_and_wheels"].append(np.zeros(16, dtype=np.float32))  # placeholder
                rollout_results["q_values"].append(q_values)
                rollout_results["state_float"].append(floats)
                rollout_results["meters_advanced_along_centerline"].append(distance_since_track_begin)
                rollout_results["damages"].append(state["damage_overall"])
                rollout_results["tires_skid"].append(max(state["slips"]))
                rollout_results["wheels_off_track"].append(sum(wheels_off_track))
                rollout_results["throttle"].append(float(state["throttle"]))
                rollout_results["brake"].append(float(state["brake"]))
                rollout_results["brake_temperature"].append(float(max(state["braketemps"])))
                rollout_results["other_vehicles_mean_advancement"].append(other_obs.mean_advancement)
                rollout_results["other_vehicles_advancement_count"].append(other_obs.advancement_count)
                rollout_results["other_vehicles_in_range_count"].append(other_obs.in_range_count)
                rollout_results["overlaps_other_vehicle"].append(overlaps_other_vehicle)

                if on_state is not None:
                    on_state(
                        state=state,
                        frame=frame,
                        floats=floats,
                        current_zone_idx=current_zone_idx,
                        distance_since_track_begin=distance_since_track_begin,
                        race_time_ms=race_time_ms,
                        action_idx=action_idx,
                        action_was_greedy=action_was_greedy,
                    )

                pc_input = time.perf_counter_ns()
                end_race_stats["instrumentation__request_inputs_and_speed"] += time.perf_counter_ns() - pc_input

                self.request_inputs(action_idx)
                self.iface.step_complete()
                state = self.iface.get_state()

                race_time_ms = int(round(float(state["sim_time"]) * 1000))
                n_th_action_we_compute += 1

            # Normalize instrumentation to a per-50ms basis like the TM code.
            race_time_for_norm = max(end_race_stats.get("race_time_for_ratio", race_time_ms), 1)
            for key in (
                "instrumentation__grab_floats",
                "instrumentation__exploration_policy",
                "instrumentation__request_inputs_and_speed",
            ):
                end_race_stats[key] = end_race_stats[key] / race_time_for_norm * 50

            if "race_finished" not in end_race_stats:
                end_race_stats["race_finished"] = False
                end_race_stats["race_time"] = config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms
                end_race_stats["race_time_for_ratio"] = max(race_time_ms, 1)

            if rollout_results["furthest_zone_idx"] == start_zone_idx and len(set(rollout_results["actions"])) <= 1:
                print(f"Warning: vehicle {self.tmi_port} did not advance or attempt more than 1 kind of action. discarding rollout due to possible glitched spawn")
                # print(rollout_results)
                self.last_rollout_crashed = True

            # Ensure starting-frame q-values exist even for zero-length edge cases.
            if "value_starting_frame" not in end_race_stats:
                end_race_stats["value_starting_frame"] = 0.0
                end_race_stats["q_value_0_starting_frame"] = 0.0

        except Exception as err:#(ConnectionError, OSError, TimeoutError) as err:
            print("Cutoff rollout due to vehicle interface error:", err)
            end_race_stats["tmi_protection_cutoff"] = True
            end_race_stats["race_finished"] = False
            end_race_stats["race_time"] = config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms
            end_race_stats["race_time_for_ratio"] = max(race_time_ms, 1)
            end_race_stats["value_starting_frame"] = end_race_stats.get("value_starting_frame", 0.0)
            end_race_stats["q_value_0_starting_frame"] = end_race_stats.get("q_value_0_starting_frame", 0.0)
            self.last_rollout_crashed = True
            self.iface = None
        finally:
            if ghost_slot_history:
                self.last_ghost_trajectory = np.asarray(ghost_slot_history, dtype=np.float32)
            if self.vehicle_states is not None:
                self.vehicle_states.clear()

        return rollout_results, end_race_stats
