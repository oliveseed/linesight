"""Minimal shared-memory exchange of vehicle state between collector processes.

Each collector owns one fixed-size slot in a process-shared float32 buffer.
When ghost replay is enabled the buffer has extra trailing slots (one per
ghost vehicle) that a separate ghost process writes to, and real collectors
read them like any other vehicle. A slot contains:

    [x, y, z, vx, vy, vz, zone_idx, distance_along_centerline_m, sim_time_s, off_track, forward_x, forward_y]

The first six values are world position and world velocity. The remaining
values are the collector's current virtual-checkpoint index, distance along the
centerline, simulation time, whether any wheel is off-track, and the XY
components of the vehicle's forward unit vector, which let consumers filter
in-range vehicles, exclude off-track agents from relative advancement
baselines, compute oriented bounding rectangles on the XY-plane, and handle
asynchronous/stale snapshots and rollouts being reset.

Slots are initialized to NaN so an unpublished slot is never mistaken for a
vehicle at the world origin. Collectors publish asynchronously and lock-free
(last write wins) and read snapshots of the other slots.
"""

from __future__ import annotations

import ctypes

import numpy as np
import torch.multiprocessing as mp

POSITION_SLICE = slice(0, 3)
VELOCITY_SLICE = slice(3, 6)
ZONE_IDX_COLUMN = 6
DISTANCE_ALONG_COLUMN = 7
SIM_TIME_COLUMN = 8
OFF_TRACK_COLUMN = 9
FORWARD_X_COLUMN = 10
FORWARD_Y_COLUMN = 11
STATE_DIM = 12
WORLD_STATE_DIM = 6


def create_shared_vehicle_state_buffer(num_collectors: int):
    """Allocate a process-shared buffer with one 12-float slot per collector."""
    if num_collectors < 1:
        raise ValueError(f"num_collectors must be >= 1, got {num_collectors}")
    buffer = mp.RawArray(ctypes.c_float, num_collectors * STATE_DIM)
    np.frombuffer(buffer, dtype=np.float32)[:] = np.nan
    return buffer


class SharedVehicleState:
    """Per-collector view of the shared vehicle-state slots."""

    __slots__ = ("_other_indices", "_slots", "num_collectors", "slot_index")

    def __init__(self, shared_buffer, slot_index: int):
        slots = np.frombuffer(shared_buffer, dtype=np.float32)
        if slots.size == 0 or slots.size % STATE_DIM != 0:
            raise ValueError(f"shared vehicle-state buffer size {slots.size} is not a positive multiple of {STATE_DIM}")
        self._slots = slots.reshape(-1, STATE_DIM)
        self.num_collectors = self._slots.shape[0]
        if not 0 <= slot_index < self.num_collectors:
            raise IndexError(f"slot_index {slot_index} out of range for {self.num_collectors} slots")
        self.slot_index = int(slot_index)
        self._other_indices = np.array(
            [i for i in range(self.num_collectors) if i != self.slot_index],
            dtype=np.intp,
        )

    def publish(
        self,
        position,
        velocity,
        zone_idx=None,
        distance_along_centerline=None,
        sim_time=None,
        off_track=False,
        forward=None,
    ) -> None:
        """Publish this collector's latest state.

        The metadata arguments are optional for backwards compatibility; when
        omitted, those columns are set to NaN and are ignored by consumers.
        ``forward`` is the vehicle's forward unit vector; its XY components
        define the vehicle's orientation on the XY-plane.
        """
        slot = self._slots[self.slot_index]
        slot[POSITION_SLICE] = position
        slot[VELOCITY_SLICE] = velocity
        slot[ZONE_IDX_COLUMN] = np.nan if zone_idx is None else float(zone_idx)
        slot[DISTANCE_ALONG_COLUMN] = (
            np.nan if distance_along_centerline is None else float(distance_along_centerline)
        )
        slot[SIM_TIME_COLUMN] = np.nan if sim_time is None else float(sim_time)
        slot[OFF_TRACK_COLUMN] = 1.0 if off_track else 0.0
        if forward is None:
            slot[FORWARD_X_COLUMN] = np.nan
            slot[FORWARD_Y_COLUMN] = np.nan
        else:
            slot[FORWARD_X_COLUMN] = float(forward[0])
            slot[FORWARD_Y_COLUMN] = float(forward[1])

    def clear(self) -> None:
        """Mark this collector's slot as unpublished (NaN)."""
        self._slots[self.slot_index] = np.nan

    def read_own_full(self) -> np.ndarray:
        """Return a snapshot of this slot's full 12-float state."""
        return self._slots[self.slot_index].copy()

    def publish_slot(self, slot_values) -> None:
        """Write a complete already-formatted 12-float slot (used by ghosts)."""
        self._slots[self.slot_index] = slot_values

    def read_all(self) -> np.ndarray:
        """Return a snapshot of every collector's world pos/vel, shape (n, 6)."""
        return self._slots[:, :WORLD_STATE_DIM].copy()

    def read_all_full(self) -> np.ndarray:
        """Return a snapshot of every collector's full slot, shape (n, 12)."""
        return self._slots.copy()

    def read_others(self) -> np.ndarray:
        """Return a snapshot of the other collectors' world pos/vel, shape (n - 1, 6).

        Rows are ordered by ascending collector slot index with this collector's
        own slot omitted.
        """
        return self._slots[self._other_indices, :WORLD_STATE_DIM].copy()

    def read_others_full(self) -> np.ndarray:
        """Return a snapshot of the other collectors' full slots, shape (n - 1, 12)."""
        return self._slots[self._other_indices].copy()
