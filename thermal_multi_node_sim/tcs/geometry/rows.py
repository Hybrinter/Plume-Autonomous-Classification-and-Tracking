"""Warm-up of the compiled row kernels.

Functions
---------
warm_up
    Compiles (or loads from the Numba cache) both compiled kernels by running the
    compiled rows of a tiny scene once. The thread pool of the trace calls it in the
    main thread before it starts the rows, so that no two threads compile at once.

Non-obvious behaviour:
- It does nothing and returns False when ``accel.numba_available()`` is False (no
  Numba, ``TCS_NO_NUMBA=1`` or the test hook), so it never imports Numba then.
- The tiny scene holds every kind and both code paths that depend on the scene: a
  rectangle with a rectangular and a disc hole, a disc and a cylinder of side IN. The
  argument types are those of production, so the compiled specialisation is the one the
  rows use.

Satisfies: speed-up spec 4.2 item 7 (warm-up before the pool).
"""

import numpy as np

from .. import accel
from .shapes import CylinderSide, Surface, make_cylinder, make_disc, make_rect
from .trace import TraceSettings, prepare_trace, trace_row_compiled
from .visibility import prepare_visibility, visibility_row_compiled


def _tiny_scene() -> tuple[Surface, ...]:
    """A scene of every shape kind with holes.

    Inputs: none.
    Outputs: tuple[Surface, ...], four surfaces.
    """
    z = np.array([0.0, 0.0, 1.0])
    holes = (
        make_rect(np.array([0.1, 0.1, 0.0]), np.array([0.2, 0.0, 0.0]), np.array([0.0, 0.2, 0.0])),
        make_disc(np.array([0.7, 0.7, 0.0]), z, 0.1),
    )
    plate = make_rect(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    return (
        Surface("plate", plate, holes=holes),
        Surface("disc", make_disc(np.array([0.5, 0.5, 0.5]), -z, 0.3)),
        Surface("bore", make_cylinder(np.array([0.5, 0.5, 1.0]), z, 0.2, 0.4, CylinderSide.IN)),
        Surface("near", make_disc(np.array([0.5, 0.5, 2.0]), -z, 0.5), receive_only=True),
    )


def warm_up() -> bool:
    """Compile both compiled kernels on a tiny scene, in the calling thread.

    Inputs: none.
    Outputs: bool, True when the kernels ran, False when Numba is not available.
    Notes: takes seconds the first time on a machine (compilation), about 0.1 s when the
    Numba cache is filled.
    """
    if not accel.numba_available():
        return False
    surfaces = _tiny_scene()
    tplan = prepare_trace(surfaces, TraceSettings(rays_per_surface=64, seed=1))
    vplan = prepare_visibility(surfaces, 16)
    for i in range(len(surfaces)):
        trace_row_compiled(tplan, i)
        visibility_row_compiled(vplan, i)
    return True
