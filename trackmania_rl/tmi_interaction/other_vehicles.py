"""Observations and relative-advancement tracking for other vehicles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

POSITION_SLICE = slice(0, 3)
VELOCITY_SLICE = slice(3, 6)
ZONE_IDX_COLUMN = 6
DISTANCE_ALONG_COLUMN = 7
SIM_TIME_COLUMN = 8
OFF_TRACK_COLUMN = 9
FORWARD_X_COLUMN = 10
FORWARD_Y_COLUMN = 11
MIN_STATE_COLUMNS = 9
MIN_OVERLAP_STATE_COLUMNS = 12
FEATURES_PER_VEHICLE = 6


def _resolve_slot_split(
    n_vehicles: int,
    n_front: int | None = None,
    n_behind: int | None = None,
) -> tuple[int, int]:
    """Validate and return (front, behind) input slot counts."""
    total = int(n_vehicles)
    if n_front is None and n_behind is None:
        front = total // 2
        behind = total - front
    elif n_front is None:
        behind = int(n_behind)
        front = total - behind
    elif n_behind is None:
        front = int(n_front)
        behind = total - front
    else:
        front = int(n_front)
        behind = int(n_behind)
    if total < 0 or front < 0 or behind < 0 or front + behind != total:
        raise ValueError(
            f"invalid other-vehicle input split: total={total}, front={front}, behind={behind}; "
            "front + behind must equal n_other_vehicles_in_inputs"
        )
    return front, behind


def get_other_vehicle_input_counts(config) -> tuple[int, int, int]:
    """Read the configured (total, front, behind) other-vehicle input counts."""
    total = int(getattr(config, "n_other_vehicles_in_inputs", 4))
    front = int(getattr(config, "n_other_vehicles_front_in_inputs", total // 2))
    behind = int(getattr(config, "n_other_vehicles_behind_in_inputs", total - front))
    front, behind = _resolve_slot_split(total, front, behind)
    return total, front, behind


def _planar_axes(forward_xy) -> npt.NDArray[np.float32] | None:
    """Return (forward, lateral) unit axes on the XY-plane, or None if degenerate."""
    forward_xy = np.asarray(forward_xy, dtype=np.float32)
    if forward_xy.shape != (2,) or not np.all(np.isfinite(forward_xy)):
        return None
    norm = float(np.linalg.norm(forward_xy))
    if norm <= 1e-8:
        return None
    forward = forward_xy / norm
    lateral = np.array([-forward[1], forward[0]], dtype=np.float32)
    return np.stack((forward, lateral))


def vehicle_bounding_rectangle(
    position,
    forward,
    length: float,
    width: float,
) -> npt.NDArray[np.float32] | None:
    """Corners of a vehicle's oriented bounding rectangle on the XY-plane.

    ``position`` and ``forward`` are 3D world vectors; only their XY
    components are used. The rectangle is centered on the vehicle position,
    extends ``length`` along the forward direction and ``width`` laterally.
    Returns four (x, y) corners in order around the perimeter, or None if the
    horizontal forward direction is degenerate.
    """
    position = np.asarray(position, dtype=np.float32)
    if position.shape[0] < 2 or not np.all(np.isfinite(position[:2])):
        return None
    axes = _planar_axes(np.asarray(forward, dtype=np.float32)[:2])
    if axes is None:
        return None
    forward_axis, lateral_axis = axes
    center = position[:2]
    half_extents = 0.5 * length * forward_axis, 0.5 * width * lateral_axis
    return np.stack(
        (
            center + half_extents[0] + half_extents[1],
            center + half_extents[0] - half_extents[1],
            center - half_extents[0] - half_extents[1],
            center - half_extents[0] + half_extents[1],
        )
    )


def rectangles_overlap(
    center_a,
    forward_a,
    center_b,
    forward_b,
    length: float,
    width: float,
) -> bool:
    """Return True when two oriented vehicle rectangles overlap on the XY-plane.

    Uses the separating axis theorem: two convex rectangles on a plane are
    disjoint iff one of their four edge normals separates them.
    """
    axes_a = _planar_axes(np.asarray(forward_a, dtype=np.float32)[:2])
    axes_b = _planar_axes(np.asarray(forward_b, dtype=np.float32)[:2])
    if axes_a is None or axes_b is None:
        return False
    center_a = np.asarray(center_a, dtype=np.float32)[:2]
    center_b = np.asarray(center_b, dtype=np.float32)[:2]
    if not (np.all(np.isfinite(center_a)) and np.all(np.isfinite(center_b))):
        return False
    delta = center_b - center_a
    half_length = 0.5 * length
    half_width = 0.5 * width
    for axis in (axes_a[0], axes_a[1], axes_b[0], axes_b[1]):
        distance = abs(float(delta.dot(axis)))
        radius_a = half_length * abs(float(axes_a[0].dot(axis))) + half_width * abs(float(axes_a[1].dot(axis)))
        radius_b = half_length * abs(float(axes_b[0].dot(axis))) + half_width * abs(float(axes_b[1].dot(axis)))
        if distance >= radius_a + radius_b:
            return False
    return True


def any_vehicle_overlap(
    own_position,
    own_forward,
    other_states,
    length: float,
    width: float,
) -> bool:
    """Return True when the own vehicle's rectangle overlaps any other vehicle's."""
    rows = _valid_rows(other_states)
    if rows is None or rows.shape[1] < MIN_OVERLAP_STATE_COLUMNS:
        return False
    for row in rows:
        if not np.all(np.isfinite(row[:MIN_OVERLAP_STATE_COLUMNS])):
            continue
        if rectangles_overlap(
            own_position,
            own_forward,
            row[POSITION_SLICE],
            row[FORWARD_X_COLUMN : FORWARD_Y_COLUMN + 1],
            length,
            width,
        ):
            return True
    return False


@dataclass
class OtherVehicleObservation:
    """Per-frame policy features and relative-advancement statistics."""

    features: npt.NDArray[np.float32]
    mean_advancement: float = 0.0
    advancement_count: int = 0
    in_range_count: int = 0


def _valid_rows(other_states) -> npt.NDArray[np.float32] | None:
    if other_states is None:
        return None
    rows = np.asarray(other_states, dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] < MIN_STATE_COLUMNS or rows.shape[0] == 0:
        return None
    return rows


def _in_range_entries(other_states, own_zone_idx: int, zone_range: float):
    rows = _valid_rows(other_states)
    if rows is None:
        return []
    entries = []
    for row_index, row in enumerate(rows):
        if not np.all(np.isfinite(row[:MIN_STATE_COLUMNS])):
            continue
        other_zone_idx = round(float(row[ZONE_IDX_COLUMN]))
        if abs(other_zone_idx - int(own_zone_idx)) > zone_range:
            continue
        entries.append((row_index, other_zone_idx, row))
    return entries


def _row_is_off_track(row) -> bool:
    """Return True when a state row reports any wheel off-track.

    Legacy 9-column rows without the off-track flag are treated as on-track.
    Non-finite or missing flags are treated as off-track so they cannot
    contribute to another agent's relative-advancement baseline.
    """
    if row.shape[0] <= OFF_TRACK_COLUMN:
        return False
    off_track = row[OFF_TRACK_COLUMN]
    if not np.isfinite(off_track):
        return True
    return bool(off_track != 0.0)


def _features_from_entries(
    entries,
    own_position,
    own_velocity,
    R_inv,
    own_zone_idx: int,
    n_vehicles: int,
    n_front: int | None = None,
    n_behind: int | None = None,
) -> npt.NDArray[np.float32]:
    features = np.zeros((n_vehicles, FEATURES_PER_VEHICLE), dtype=np.float32)
    if entries and n_vehicles > 0:
        # Split the fixed input slots between the nearest vehicles in front of
        # and behind the observing car. Same-zone vehicles count as in front.
        # Then present the selected vehicles in ascending zone order.
        max_front, max_behind = _resolve_slot_split(n_vehicles, n_front, n_behind)
        own_zone = int(own_zone_idx)

        def sort_key(entry):
            return abs(entry[1] - own_zone), entry[1], entry[0]

        behind = sorted((entry for entry in entries if entry[1] < own_zone), key=sort_key)[:max_behind]
        front = sorted((entry for entry in entries if entry[1] >= own_zone), key=sort_key)[:max_front]
        selected = sorted(behind + front, key=lambda entry: (entry[1], entry[0]))

        own_position = np.asarray(own_position, dtype=np.float32)
        own_velocity = np.asarray(own_velocity, dtype=np.float32)
        R_inv = np.asarray(R_inv, dtype=np.float32)
        for slot, (_row_index, _zone_idx, row) in enumerate(selected):
            features[slot, :3] = R_inv.dot(row[POSITION_SLICE] - own_position)
            features[slot, 3:] = R_inv.dot(row[VELOCITY_SLICE] - own_velocity)
    return features.reshape(-1)


def build_other_vehicle_features(
    other_states,
    own_position,
    own_velocity,
    R_inv,
    own_zone_idx: int,
    n_vehicles: int,
    zone_range: float,
    n_front: int | None = None,
    n_behind: int | None = None,
) -> npt.NDArray[np.float32]:
    """Build zero-padded features for in-range vehicles.

    At most ``n_front`` slots show the nearest in-range vehicles in front of
    the observing car (same zone counts as in front), and at most ``n_behind``
    show the nearest behind. ``n_front + n_behind`` must equal ``n_vehicles``;
    if both are omitted the slots split evenly. Features are ordered by zone
    index (ascending). Each vehicle contributes relative position (right,
    forward, up) followed by relative velocity (right, forward, up), expressed
    in the observing car's reference frame.
    """
    entries = _in_range_entries(other_states, own_zone_idx, zone_range)
    return _features_from_entries(
        entries,
        own_position,
        own_velocity,
        R_inv,
        own_zone_idx,
        n_vehicles,
        n_front=n_front,
        n_behind=n_behind,
    )


class OtherVehicleTracker:
    """Stateful per-collector tracker for features and relative advancement.

    Advancement is only compared for vehicles that are in range on two
    consecutive observations. Vehicles entering or leaving range reset their
    history, and snapshots with stale/reset timestamps or implausible jumps are
    ignored, so membership changes do not create fake advancement spikes.
    """

    def __init__(
        self,
        n_vehicles: int,
        max_speed_mps: float = 200.0,
        n_front: int | None = None,
        n_behind: int | None = None,
    ):
        self.n_vehicles = int(n_vehicles)
        self.n_front, self.n_behind = _resolve_slot_split(self.n_vehicles, n_front, n_behind)
        self.max_speed_mps = float(max_speed_mps)
        self._prev_own_sim_time: float | None = None
        self._prev_in_range: dict[int, tuple[int, float, float]] = {}

    def reset(self) -> None:
        self._prev_own_sim_time = None
        self._prev_in_range.clear()

    def observe(
        self,
        other_states,
        own_position,
        own_velocity,
        R_inv,
        own_zone_idx: int,
        own_sim_time: float,
        zone_range: float,
        n_front: int | None = None,
        n_behind: int | None = None,
    ) -> OtherVehicleObservation:
        entries = _in_range_entries(other_states, own_zone_idx, zone_range)
        if n_front is None and n_behind is None:
            n_front, n_behind = self.n_front, self.n_behind
        else:
            n_front, n_behind = _resolve_slot_split(self.n_vehicles, n_front, n_behind)
        features = _features_from_entries(
            entries,
            own_position,
            own_velocity,
            R_inv,
            own_zone_idx,
            self.n_vehicles,
            n_front=n_front,
            n_behind=n_behind,
        )

        # Off-track agents remain visible in observations, but they do not
        # contribute to the relative-advancement baseline. Dropping them from
        # the history also makes their return from off-track start a fresh
        # in-range interval instead of averaging over the off-track period.
        current_in_range = {
            row_index: (zone_idx, float(row[DISTANCE_ALONG_COLUMN]), float(row[SIM_TIME_COLUMN]))
            for row_index, zone_idx, row in entries
            if not _row_is_off_track(row)
        }

        own_sim_time = float(own_sim_time)
        own_dt = 0.0
        if np.isfinite(own_sim_time) and self._prev_own_sim_time is not None:
            own_dt = own_sim_time - self._prev_own_sim_time

        advancements = []
        if own_dt > 0.0:
            for row_index, (_zone_idx, distance, sim_time) in current_in_range.items():
                previous = self._prev_in_range.get(row_index)
                if previous is None:
                    continue
                previous_distance, previous_sim_time = previous[1], previous[2]
                dt_other = sim_time - previous_sim_time
                if dt_other <= 0.0:
                    # Stale snapshot (or a reset/rollout restart): no valid rate.
                    continue
                rate = (distance - previous_distance) / dt_other
                if not np.isfinite(rate) or abs(rate) > self.max_speed_mps:
                    continue
                advancements.append(rate * own_dt)

        self._prev_in_range = current_in_range if np.isfinite(own_sim_time) else {}
        self._prev_own_sim_time = own_sim_time if np.isfinite(own_sim_time) else None

        if advancements:
            mean_advancement = float(np.mean(advancements))
            advancement_count = len(advancements)
        else:
            mean_advancement = 0.0
            advancement_count = 0

        return OtherVehicleObservation(
            features=features,
            mean_advancement=mean_advancement,
            advancement_count=advancement_count,
            in_range_count=len(entries),
        )
