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
from trackmania_rl.tmi_interaction.bng_interface import VehicleInterface
from trackmania_rl.tmi_interaction.other_vehicles import (
    build_other_vehicle_features,
    get_other_vehicle_input_counts,
)
from trackmania_rl import contact_materials


class GameInstanceManager:
    """Manages one BNG vehicle connection and runs rollouts for the collector."""

    def __init__(
        self,
        game_spawning_lock,
        max_overall_duration_ms=2000,
        max_minirace_duration_ms=2000,
        tmi_port=None,
        vehicle_states=None,
    ):
        self.iface = None
        self.max_overall_duration_ms = max_overall_duration_ms
        self.max_minirace_duration_ms = max_minirace_duration_ms
        self.tmi_port = tmi_port
        self.game_spawning_lock = game_spawning_lock
        self.last_rollout_crashed = False
        self.vehicle_states = vehicle_states
        self.other_vehicle_states = None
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
        target_zone, next_zone = zone_centers[zone_idx], zone_centers[zone_idx + 1]
        d = next_zone - target_zone
        d /= np.linalg.norm(d)
        dx, dy, dz = d
        angle = -np.arctan2(dx, -dy)
        self.iface.reset_and_teleport(list(target_zone), [0, 0, angle])

    def _build_float_inputs(
        self,
        state: dict,
        current_zone_idx: int,
        zone_centers: npt.NDArray,
        distance_to_centerline: float,
        distance_since_track_begin: float,
        distance_from_start_track_to_prev_zone_transition: npt.NDArray,
        actions: list,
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
            config_copy.inputs[actions[k] if k >= 0 else config_copy.action_forward_idx]
            for k in range(len(actions) - config_copy.n_prev_actions_in_inputs, len(actions))
        ]

        # Map available BNG signals into the gear/wheels block; pad the rest.
        slip = np.asarray(state["slips"], dtype=np.float32)
        downforce = np.asarray(state["downforces"], dtype=np.float32) / (1536 * 9.81)  # hard coded car weight
        braketemps = np.asarray(state["braketemps"], dtype=np.float32)
        wheel_contact_types = np.asarray(
            [
                i == contact_materials.physics_behavior_fromint[whl]
                for whl in state["materials"]
                for i in range(config_copy.n_contact_material_physics_behavior_types)
            ],
            dtype=np.float32,
        )

        sim_state_car_gear_and_wheels = np.concatenate(
            [
                np.array(
                    [
                        float(state["throttle"]),
                        float(state["brake"]),
                        float(state["steering"]),
                        0.0, # make the vehicle believe that it is not damanged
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
                        np.max(braketemps),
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
        # # The distance array is indexed by zone transition; use finish_idx-aligned value.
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
                distance_to_centerline,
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
    ):
        finish_idx = len(zone_centers) - 1 - config_copy.n_zone_centers_extrapolate_after_end_of_map
        first_zone_idx = config_copy.n_zone_centers_extrapolate_before_start_of_map
        vcp = make_virtual_checkpoints(zone_centers, finish_idx)
        zone_transitions = vcp.zone_transitions
        distance_between_zone_transitions = vcp.distance_between_zone_transitions
        distance_from_start_track_to_prev_zone_transition = vcp.distance_from_start_track_to_prev_zone_transition
        normalized_vector_along_track_axis = vcp.normalized_vector_along_track_axis

        self.ensure_vehicle_connected()

        actions = []

        # All rollouts start from the beginning of the map so that zone-indexed
        # survival statistics are comparable across rollouts.
        start_zone_idx = first_zone_idx #np.random.randint(first_zone_idx+16000, first_zone_idx+16100)

        self.last_rollout_crashed = False
        current_zone_idx = start_zone_idx
        last_progress_improvement_ms = 0
        n_th_action_we_compute = 0
        race_time_ms = 0
        furthest_zone_idx = 0

        try:
            # Reset puts the vehicle at the start and clears its timers/state.
            # self.iface.reset()
            self._reset_to_zone(zone_centers, start_zone_idx)
            self.iface.step_complete()

            # TODO: fix the reset bug to avoid having to do this
            _ = self.iface.get_state()
            self.iface.step_complete()

            state = self.iface.get_state()
            race_time_ms = int(round(float(state["sim_time"]) * 1000))

            # print("initial state", state)

            this_rollout_is_finished = False
            while not this_rollout_is_finished:
                position = np.asarray(state["position"], dtype=np.float32)
                current_zone_idx = update_current_zone_idx(
                    current_zone_idx,
                    zone_centers,
                    position,
                    config_copy.max_allowable_distance_to_virtual_checkpoint,
                    start_zone_idx,  # first_zone_idx,
                    finish_idx,
                )

                if current_zone_idx > furthest_zone_idx:
                    last_progress_improvement_ms = race_time_ms
                    furthest_zone_idx = current_zone_idx

                distance_to_centerline = self._distance_to_centerline(position, current_zone_idx, zone_centers)
                
                distance_since_track_begin = self._meters_along_centerline(
                    position,
                    current_zone_idx,
                    zone_transitions,
                    distance_between_zone_transitions,
                    distance_from_start_track_to_prev_zone_transition,
                    normalized_vector_along_track_axis,
                )

                wheels_off_track = [whl in contact_materials.forbidden_materials for whl in state["materials"]]

                if self.vehicle_states is not None:
                    self.vehicle_states.publish(
                        position,
                        np.asarray(state["velocity"], dtype=np.float32),
                        zone_idx=current_zone_idx,
                        distance_along_centerline=distance_since_track_begin,
                        sim_time=float(state["sim_time"]),
                        off_track=any(wheels_off_track),
                        forward=np.asarray(state["forward_vector"], dtype=np.float32),
                    )
                    self.other_vehicle_states = self.vehicle_states.read_others_full()
                else:
                    self.other_vehicle_states = None

                floats = self._build_float_inputs(
                    state,
                    current_zone_idx,
                    zone_centers,
                    distance_to_centerline,
                    distance_since_track_begin,
                    distance_from_start_track_to_prev_zone_transition,
                    actions,
                )

                frame = self._blank_frame()
                # frame = self.iface.get_visual_input(vis_type="depth")

                # Finished the race (reached final real VCP).
                if current_zone_idx >= finish_idx:
                    truncation_reason = "finish"
                    this_rollout_is_finished = True
                    break

                # Failed to finish in time / no progress.
                if (
                    race_time_ms > self.max_overall_duration_ms
                    or race_time_ms > last_progress_improvement_ms + self.max_minirace_duration_ms
                ):
                    truncation_reason = "timeout"
                    this_rollout_is_finished = True
                    break

                (
                    action_idx,
                    action_was_greedy,
                    q_value,
                    q_values,
                ) = exploration_policy(frame, floats)

                actions.append(action_idx)

                # Vehicle got too damaged
                if state["damage_overall"] >= 15000:#config_copy.damage_tolerance:
                    truncation_reason = "crash"
                    this_rollout_is_finished = True
                    break

                self.request_inputs(action_idx)
                self.iface.step_complete()
                state = self.iface.get_state()

                race_time_ms = int(round(float(state["sim_time"]) * 1000))
                # n_th_action_we_compute += 1

        except (ConnectionError, OSError, TimeoutError) as err:  # (ConnectionError, OSError, TimeoutError) as err:
            print("Cutoff rollout due to vehicle interface error:", err)
            truncation_reason = "error"
            self.last_rollout_crashed = True
            self.iface = None
        finally:
            if self.vehicle_states is not None:
                self.vehicle_states.clear()

        result = {
            "start_zone_idx": int(start_zone_idx),
            "furthest_zone_idx": int(furthest_zone_idx),
            "end_zone_idx": int(current_zone_idx),
            "race_time_ms": int(race_time_ms),
            "truncation_reason": truncation_reason,
            "damage_level": state["damage_overall"],
            "race_finished": truncation_reason == "finish",
        }
        return result
