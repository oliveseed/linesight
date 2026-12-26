"""Minimal shared-memory exchange of vehicle state between collector processes.

Each collector owns one fixed-size slot in a process-shared float32 buffer.
A slot contains the vehicle's world position and world velocity:

    [x, y, z, vx, vy, vz]

Collectors publish asynchronously and lock-free (last write wins) and read
snapshots of the other slots. The exchange only makes the latest published
states available inside the rollout loops; nothing consumes them yet.
"""

from __future__ import annotations

import ctypes

import numpy as np
import torch.multiprocessing as mp

POSITION_SLICE = slice(0, 3)
VELOCITY_SLICE = slice(3, 6)
STATE_DIM = 6


def create_shared_vehicle_state_buffer(num_collectors: int):
    """Allocate a process-shared buffer with one 6-float slot per collector."""
    if num_collectors < 1:
        raise ValueError(f"num_collectors must be >= 1, got {num_collectors}")
    return mp.RawArray(ctypes.c_float, num_collectors * STATE_DIM)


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

    def publish(self, position, velocity) -> None:
        """Publish this collector's world position and velocity."""
        slot = self._slots[self.slot_index]
        slot[POSITION_SLICE] = position
        slot[VELOCITY_SLICE] = velocity

    def read_all(self) -> np.ndarray:
        """Return a snapshot of every collector's latest slot, shape (n, 6)."""
        return self._slots.copy()

    def read_others(self) -> np.ndarray:
        """Return a snapshot of the other collectors' latest slots, shape (n - 1, 6).

        Rows are ordered by ascending collector slot index with this collector's
        own slot omitted.
        """
        return self._slots[self._other_indices].copy()
