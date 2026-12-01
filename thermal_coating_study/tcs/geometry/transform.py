"""Rigid moves of shapes and surfaces, and the rotations a pose or placement needs.

Functions
---------
rotation_about_axis
    Right-handed rotation matrix about a unit axis (Rodrigues).
translation_for_pivot
    The translation that makes ``x -> R x + t`` turn about a pivot point:
    ``t = p - R p``.
transform_shape, transform_surface
    Rigid move ``x -> R x + t`` of a shape, or of a surface with its holes. R must be a
    proper rotation (orthonormal, det +1, checked to 1e-9).
"""

import math

import numpy as np

from ..types import FloatArray
from .shapes import Cylinder, Disc, FlatShape, Rect, Shape, ShapeKind, Surface, unit_vector

_ROT_TOL: float = 1e-9


def rotation_about_axis(axis: FloatArray, angle_rad: float) -> FloatArray:
    """Return the rotation matrix of a right-handed turn about an axis.

    Inputs: axis (FloatArray, (3,)), any non-zero vector; angle_rad (float).
    Outputs: FloatArray, (3, 3).
    """
    a = unit_vector(axis, "rotation axis")
    k = np.array(
        [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]]
    )  # np.ndarray[float64, (3, 3)]
    out: FloatArray = np.eye(3) + math.sin(angle_rad) * k + (1.0 - math.cos(angle_rad)) * (k @ k)
    return out


def translation_for_pivot(rotation: FloatArray, pivot: FloatArray) -> FloatArray:
    """Return the translation that turns ``rotation`` about ``pivot``.

    Inputs: rotation (FloatArray, (3, 3)); pivot (FloatArray, (3,)), m.
    Outputs: FloatArray, (3,), ``pivot - rotation @ pivot``.
    """
    p = np.asarray(pivot, dtype=np.float64).reshape(3)  # np.ndarray[float64, (3,)]
    out: FloatArray = p - np.asarray(rotation, dtype=np.float64) @ p
    return out


def _check_rotation(rotation: FloatArray) -> FloatArray:
    """Return a rotation as a float64 (3, 3) array after checking it is proper.

    Inputs: rotation (FloatArray, (3, 3)).
    Outputs: FloatArray, (3, 3).
    Notes: raises ValueError unless ``R R^T = I`` and ``det R = 1`` to 1e-9.
    """
    r = np.array(rotation, dtype=np.float64).reshape(3, 3)  # np.ndarray[float64, (3, 3)]
    if (
        float(np.max(np.abs(r @ r.T - np.eye(3)))) > _ROT_TOL
        or abs(float(np.linalg.det(r)) - 1.0) > _ROT_TOL
    ):
        raise ValueError("rotation must be a proper rotation matrix")
    return r


def _move_shape(shape: Shape, r: FloatArray, t: FloatArray) -> Shape:
    """Apply ``x -> r x + t`` to a shape whose rotation is already checked.

    Inputs: shape (Shape); r (FloatArray, (3, 3)); t (FloatArray, (3,)).
    Outputs: Shape of the same kind.
    """
    if shape.kind is ShapeKind.RECT:
        return Rect(corner=r @ shape.corner + t, edge_u=r @ shape.edge_u, edge_v=r @ shape.edge_v)
    if shape.kind is ShapeKind.DISC:
        return Disc(center=r @ shape.center + t, normal=r @ shape.normal, radius_m=shape.radius_m)
    return Cylinder(
        center=r @ shape.center + t,
        axis=r @ shape.axis,
        radius_m=shape.radius_m,
        length_m=shape.length_m,
        side=shape.side,
    )


def transform_shape(shape: Shape, rotation: FloatArray, translation: FloatArray) -> Shape:
    """Move a shape rigidly: every point x goes to ``rotation @ x + translation``.

    Inputs: shape (Shape); rotation (FloatArray, (3, 3)), proper rotation; translation
    (FloatArray, (3,)), m.
    Outputs: Shape of the same kind.
    Notes: raises ValueError if the rotation is not proper (orthonormal, det +1).
    """
    r = _check_rotation(rotation)
    t = np.array(translation, dtype=np.float64).reshape(3)  # np.ndarray[float64, (3,)]
    return _move_shape(shape, r, t)


def transform_surface(surface: Surface, rotation: FloatArray, translation: FloatArray) -> Surface:
    """Move a surface and its holes rigidly (see ``transform_shape``).

    Inputs: surface (Surface); rotation (FloatArray, (3, 3)); translation (FloatArray, (3,)).
    Outputs: Surface with the same id and flag.
    """
    r = _check_rotation(rotation)
    t = np.array(translation, dtype=np.float64).reshape(3)  # np.ndarray[float64, (3,)]
    holes: list[FlatShape] = []
    for h in surface.holes:
        moved = _move_shape(h, r, t)
        if moved.kind is ShapeKind.CYLINDER:
            raise ValueError(f"surface {surface.id}: a hole cannot be a cylinder")
        holes.append(moved)
    return Surface(
        id=surface.id,
        shape=_move_shape(surface.shape, r, t),
        holes=tuple(holes),
        receive_only=surface.receive_only,
    )
