# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mingdian Liu
"""A turn about an axis through the origin, for shapes and for the tensors of media."""

from __future__ import annotations

import math

import numpy as np

from openem.em.base import Component, component, entry, finite, point


def _axis(value):
    """A coordinate axis (0, 1, 2) or a vector that is not zero."""
    if np.ndim(value) == 0:
        if value not in (0, 1, 2):
            raise ValueError(f"must be 0, 1, 2 or a vector, not {value!r}")
        return int(value)
    out = point(value)
    if not any(out):
        raise ValueError("must not be a vector without a length")
    return out


@component
class RotationAroundAxis(Component):
    """A turn by ``angle`` about a coordinate axis (0, 1, 2) or a vector, counterclockwise when seen
    against the axis."""

    axis: int | tuple = entry(_axis, 0)
    angle: float = entry(finite, 0.0)

    @property
    def matrix(self) -> np.ndarray:
        """The 3 x 3 matrix that turns a vector, by Rodrigues' formula."""
        n = np.eye(3)[self.axis] if np.ndim(self.axis) == 0 else np.array(self.axis)
        n = n / np.linalg.norm(n)
        cross = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
        return np.eye(3) + (math.sin(self.angle) * cross
                            + (1 - math.cos(self.angle)) * cross @ cross)

    def rotate_vector(self, vector) -> np.ndarray:
        """A vector, or the columns of a ``(3, n)`` array, after the turn."""
        return self.matrix @ np.asarray(vector)

    def rotate_tensor(self, tensor) -> np.ndarray:
        """A 3 x 3 tensor after the turn, ``R T R^T``."""
        return self.matrix @ np.asarray(tensor) @ self.matrix.T
