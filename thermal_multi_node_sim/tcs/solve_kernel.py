"""Compiled time-step kernel: the implicit steps of ``tcs.solve`` for a whole time grid.

``integrate_steps`` does for every step of a grid what ``solve._try_step`` and
``solve._newton`` do for one step, on a network without switches (fixed ``g`` and
``q_max``). ``tcs.solve`` imports this module lazily, only when ``accel.kernel_name()`` is
``"compiled"``, so ``import tcs.solve`` never imports Numba.

Non-obvious behaviour:
    - Same arithmetic as the Python path. The BDF2 / backward-Euler choice, the
      coefficients, the start guess, the residual with the soft power limit, the
      convergence test, the update test, the step limit and the positivity limit are
      those of ``_try_step`` and ``_newton``. Each node sums its terms in the order
      ``np.bincount`` sums them in ``network.residual_jacobian`` (residual: four separate
      sums combined as ``a - b + c - d``; Jacobian: the blocks conductor aa, ab, ba, bb,
      then radiation aa, ab, ba, bb). Powers use float exponents (``x ** 4.0``), which
      compile to the C ``pow`` that numpy calls; an integer exponent would compile to
      repeated products and round differently.
    - ``pow`` is the cost of an iteration (about 27 ns a call), so two exact shortcuts
      remove most calls without changing a bit: ``T ** 3.0`` and ``T ** 4.0`` are computed
      once per node per iteration and shared by every radiation link of the node; and a
      soft-limit ratio below 1e-2 (always 0 for a plain conductor, whose ``q_max`` is
      infinite) gives ``ratio ** 8 < 1.1e-16``, so ``s = 1 + ratio ** 8`` rounds to
      exactly 1.0, ``s ** y`` is exactly 1.0, and the flow and tangent factor are the
      linear ones multiplied by 1.0, as in ``network._limited``.
    - One residual per test. An iteration evaluates the residual and the Jacobian
      diagonal only; the full Jacobian of the diffusion nodes is built only when the step
      must be solved. The convergence decisions are those of ``_newton``.
    - Linear solve. LU with partial pivoting (first largest pivot, as LAPACK) written in
      the kernel. Its round-off differs from ``numpy.linalg.solve``, which is the only
      difference from the Python path. A pivot that is exactly zero counts as singular.
    - Hand-back. A step that does not converge within the iteration limit, has a singular
      matrix or a non-finite update stops the kernel. It returns that step's index; the
      row of that step is not written and the history is that before the step. The
      caller makes the step in Python (splits, least squares) and calls the kernel again.
    - No allocation per step: the work arrays are allocated once per call.
    - Pure apart from its two output buffers: it writes only the rows ``first`` to
      ``stop - 1`` of ``temps_out`` and the history row ``prev``.

Functions: integrate_steps.

Satisfies: speed-up spec 8.1 items 1 to 5.
"""

import math

import numpy as np
import numpy.typing as npt

from . import accel
from .types import FloatArray

IntArray = npt.NDArray[np.int64]

_RATIO_CLIP = 1.0e30
_RATIO_LINEAR = 1.0e-2


@accel.jit
def integrate_steps(
    grid: FloatArray,
    loads: FloatArray,
    temps_out: FloatArray,
    first: int,
    free_idx: IntArray,
    cap_free: FloatArray,
    cond_a: IntArray,
    cond_b: IntArray,
    g: FloatArray,
    q_max: FloatArray,
    rad_a: IntArray,
    rad_b: IntArray,
    k_rad: FloatArray,
    has_prev: bool,
    prev: FloatArray,
    h_prev: float,
    residual_tol_w: float,
    roundoff_factor: float,
    step_tol_k: float,
    max_step_k: float,
    max_iterations: int,
    bdf2_max_step_ratio: float,
) -> tuple[int, bool, float]:
    """Make the implicit steps ``first`` to ``S`` of a grid until one must go to Python.

    Inputs:
        grid (FloatArray (S + 1,)): output times, s.
        loads (FloatArray (S + 1, N)): loads on the grid, W.
        temps_out (FloatArray (S + 1, N)): output buffer, K; row ``first - 1`` holds the
            state before step ``first``. Rows ``first`` to ``stop - 1`` are written.
        first (int): index of the first step to make, >= 1.
        free_idx (IntArray (F,)): indices of the diffusion nodes.
        cap_free (FloatArray (F,)): capacitance of each diffusion node, J/K.
        cond_a, cond_b (IntArray (L,)): conductor end nodes.
        g, q_max (FloatArray (L,)): conductances and power limits from
            ``network.link_conductances``.
        rad_a, rad_b (IntArray (R,)): radiation-link end nodes.
        k_rad (FloatArray (R,)): ``SIGMA * area factor`` of each radiation link.
        has_prev (bool): there is a previous state (BDF2 possible).
        prev (FloatArray (N,)): the previous state, K; updated in place after each step.
        h_prev (float): length of the last accepted step, s.
        residual_tol_w, roundoff_factor, step_tol_k, max_step_k (float), max_iterations
            (int), bdf2_max_step_ratio (float): the limits of ``_NewtonLimits`` and
            ``IntegratorConfig`` and ``solve._ROUNDOFF_FACTOR``.
    Outputs: tuple (stop (int), has_prev (bool), h_prev (float)). ``stop`` is ``S + 1``
    when every step was made, else the index of the step to make in Python; the history
    (``has_prev``, ``prev``, ``h_prev``) is then that before step ``stop``.
    Notes: see the module notes. The step-tolerance exit applies the unscaled update
    without the positivity limit, as ``_newton`` does. The residual, the Jacobian and the
    soft power limit are written out in the loops on purpose (helpers per step are
    20 to 30 times slower).
    """
    n_out = grid.shape[0]
    n = temps_out.shape[1]
    n_free = free_idx.shape[0]
    n_cond = cond_a.shape[0]
    n_rad = rad_a.shape[0]
    pos = np.full(n, -1, dtype=np.int64)  # np.ndarray[int64, (N,)]
    for k in range(n_free):
        pos[free_idx[k]] = k
    temps = np.empty(n)  # np.ndarray[float64, (N,)]
    acc_a = np.empty(n)  # np.ndarray[float64, (N,)]
    acc_b = np.empty(n)  # np.ndarray[float64, (N,)]
    acc_c = np.empty(n)  # np.ndarray[float64, (N,)]
    acc_d = np.empty(n)  # np.ndarray[float64, (N,)]
    diag = np.empty(n)  # np.ndarray[float64, (N,)]
    pow3 = np.empty(n)  # np.ndarray[float64, (N,)]
    pow4 = np.empty(n)  # np.ndarray[float64, (N,)]
    target = np.empty(n_free)  # np.ndarray[float64, (F,)]
    coh = np.empty(n_free)  # np.ndarray[float64, (F,)]
    load_abs = np.empty(n_free)  # np.ndarray[float64, (F,)]
    fvec = np.empty(n_free)  # np.ndarray[float64, (F,)]
    rhs = np.empty(n_free)  # np.ndarray[float64, (F,)]
    step = np.empty(n_free)  # np.ndarray[float64, (F,)]
    jac = np.empty((n_free, n_free))  # np.ndarray[float64, (F, F)]
    g_t = np.empty(n_cond)  # np.ndarray[float64, (L,)]
    d_a = np.empty(n_rad)  # np.ndarray[float64, (R,)]
    d_b = np.empty(n_rad)  # np.ndarray[float64, (R,)]

    for i in range(first, n_out):
        t_n = temps_out[i - 1]
        lw = loads[i]
        h = grid[i] - grid[i - 1]
        beta = 1.0
        for j in range(n):
            temps[j] = t_n[j]
        if has_prev and h / h_prev <= bdf2_max_step_ratio:
            w = h / h_prev
            a1 = (1.0 + w) ** 2.0 / (1.0 + 2.0 * w)
            a2 = -(w**2.0) / (1.0 + 2.0 * w)
            beta = (1.0 + w) / (1.0 + 2.0 * w)
            for k in range(n_free):
                j = free_idx[k]
                target[k] = a1 * t_n[j] + a2 * prev[j]
                ext = t_n[j] + w * (t_n[j] - prev[j])
                half = 0.5 * t_n[j]
                temps[j] = ext if (ext > half or ext != ext) else half
        else:
            for k in range(n_free):
                target[k] = t_n[free_idx[k]]
        bh = beta * h
        for k in range(n_free):
            coh[k] = cap_free[k] / bh
            load_abs[k] = abs(lw[free_idx[k]])

        converged = False
        hand_back = False
        for _ in range(max_iterations + 1):
            # Residual (bincount order) and the derivative factors of every link.
            for j in range(n):
                acc_a[j] = 0.0
                acc_b[j] = 0.0
                acc_c[j] = 0.0
                acc_d[j] = 0.0
                diag[j] = 0.0
                pow3[j] = temps[j] ** 3.0
                pow4[j] = temps[j] ** 4.0
            for m in range(n_cond):
                q_lin = g[m] * (temps[cond_a[m]] - temps[cond_b[m]])
                ratio = abs(q_lin) / q_max[m]
                if ratio > _RATIO_CLIP:
                    ratio = _RATIO_CLIP
                if ratio < _RATIO_LINEAR:
                    q = q_lin * 1.0
                    g_t[m] = g[m] * 1.0
                else:
                    s = 1.0 + ratio**8.0
                    q = q_lin * s ** (-0.125)
                    g_t[m] = g[m] * s ** (-1.125)
                acc_a[cond_a[m]] += q
                acc_b[cond_b[m]] += q
            for m in range(n_rad):
                q = k_rad[m] * (pow4[rad_a[m]] - pow4[rad_b[m]])
                d_a[m] = 4.0 * k_rad[m] * pow3[rad_a[m]]
                d_b[m] = 4.0 * k_rad[m] * pow3[rad_b[m]]
                acc_c[rad_a[m]] += q
                acc_d[rad_b[m]] += q
            # Jacobian diagonal in the block order of network.jac_idx.
            for m in range(n_cond):
                diag[cond_a[m]] += -g_t[m]
            for m in range(n_cond):
                if cond_a[m] == cond_b[m]:
                    diag[cond_a[m]] += g_t[m]
            for m in range(n_cond):
                if cond_a[m] == cond_b[m]:
                    diag[cond_a[m]] += g_t[m]
            for m in range(n_cond):
                diag[cond_b[m]] += -g_t[m]
            for m in range(n_rad):
                diag[rad_a[m]] += -d_a[m]
            for m in range(n_rad):
                if rad_a[m] == rad_b[m]:
                    diag[rad_a[m]] += d_b[m]
            for m in range(n_rad):
                if rad_a[m] == rad_b[m]:
                    diag[rad_a[m]] += d_a[m]
            for m in range(n_rad):
                diag[rad_b[m]] += -d_b[m]
            # Convergence test on every diffusion node.
            ok = True
            for k in range(n_free):
                j = free_idx[k]
                out = ((acc_a[j] - acc_b[j]) + acc_c[j]) - acc_d[j]
                f_k = (lw[j] - out) - coh[k] * (temps[j] - target[k])
                fvec[k] = f_k
                scale = abs(diag[j] - coh[k]) * abs(temps[j]) + load_abs[k]
                if not abs(f_k) < residual_tol_w + roundoff_factor * scale:
                    ok = False
            if ok:
                converged = True
                break
            # Full Jacobian of the diffusion nodes, same block order.
            for r in range(n_free):
                for c in range(n_free):
                    jac[r, c] = 0.0
            for m in range(n_cond):
                r = pos[cond_a[m]]
                if r >= 0:
                    jac[r, r] += -g_t[m]
            for m in range(n_cond):
                r = pos[cond_a[m]]
                c = pos[cond_b[m]]
                if r >= 0 and c >= 0:
                    jac[r, c] += g_t[m]
            for m in range(n_cond):
                r = pos[cond_b[m]]
                c = pos[cond_a[m]]
                if r >= 0 and c >= 0:
                    jac[r, c] += g_t[m]
            for m in range(n_cond):
                r = pos[cond_b[m]]
                if r >= 0:
                    jac[r, r] += -g_t[m]
            for m in range(n_rad):
                r = pos[rad_a[m]]
                if r >= 0:
                    jac[r, r] += -d_a[m]
            for m in range(n_rad):
                r = pos[rad_a[m]]
                c = pos[rad_b[m]]
                if r >= 0 and c >= 0:
                    jac[r, c] += d_b[m]
            for m in range(n_rad):
                r = pos[rad_b[m]]
                c = pos[rad_a[m]]
                if r >= 0 and c >= 0:
                    jac[r, c] += d_a[m]
            for m in range(n_rad):
                r = pos[rad_b[m]]
                if r >= 0:
                    jac[r, r] += -d_b[m]
            for k in range(n_free):
                jac[k, k] = jac[k, k] - coh[k]
                rhs[k] = -fvec[k]
            # LU with partial pivoting, in place, applied to rhs as it goes.
            singular = False
            for col in range(n_free):
                p = col
                amax = abs(jac[col, col])
                for r in range(col + 1, n_free):
                    v = abs(jac[r, col])
                    if v > amax:
                        amax = v
                        p = r
                if jac[p, col] == 0.0:
                    singular = True
                    break
                if p != col:
                    for c in range(n_free):
                        tmp = jac[col, c]
                        jac[col, c] = jac[p, c]
                        jac[p, c] = tmp
                    tmp = rhs[col]
                    rhs[col] = rhs[p]
                    rhs[p] = tmp
                piv = jac[col, col]
                for r in range(col + 1, n_free):
                    mult = jac[r, col] / piv
                    jac[r, col] = mult
                    if mult != 0.0:
                        for c in range(col + 1, n_free):
                            jac[r, c] -= mult * jac[col, c]
                        rhs[r] -= mult * rhs[col]
            if singular:
                hand_back = True
                break
            big = 0.0
            finite = True
            for r in range(n_free - 1, -1, -1):
                acc = rhs[r]
                for c in range(r + 1, n_free):
                    acc -= jac[r, c] * step[c]
                step[r] = acc / jac[r, r]
                v = abs(step[r])
                if not math.isfinite(v):
                    finite = False
                elif v > big:
                    big = v
            if not finite:
                hand_back = True
                break
            if big < step_tol_k:
                for k in range(n_free):
                    j = free_idx[k]
                    temps[j] = temps[j] + step[k]
                converged = True
                break
            if big > max_step_k:
                factor = max_step_k / big
                for k in range(n_free):
                    step[k] = step[k] * factor
            for k in range(n_free):
                j = free_idx[k]
                old = temps[j]
                moved = old + step[k]
                half = 0.5 * old
                temps[j] = moved if (moved > half or moved != moved) else half

        if hand_back or not converged:
            return i, has_prev, h_prev
        row = temps_out[i]
        for j in range(n):
            prev[j] = t_n[j]
            row[j] = temps[j]
        has_prev = True
        h_prev = h
    return n_out, has_prev, h_prev
