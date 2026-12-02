"""Heat flows over a solved history, the energy balance of rule E1, the mount flow and
the per-node statistics of a history (spec 5.7, 5.14; notes R14, R24).

Non-obvious behaviour:
    - ``link_flows`` evaluates every conductor (soft power limit and switch state of each
      time included) and every radiation link at every time with the kept compiled
      network (radiation as ``rad_flows_c``, vectorised over time). The conductors are
      computed for all rows of one distinct switch state in one array expression, with
      the elementwise formula of ``network._limited`` (``cond_flows_c``), so the values
      are bit-identical to one ``cond_flows_c`` call per row.
    - E1 (R24). Steady: ``P_in`` is the sum of the loads on diffusion nodes, ``P_out``
      the net flow into boundary nodes (``space`` and region nodes included); the
      imbalance is ``|P_in - P_out| / max(|P_in|, |P_out|, 1e-12)``. A history: the same
      with energies over the solved span by the trapezoid rule on the output times, and
      the change of stored energy ``sum C (T_end - T_start)`` on the output side. The
      denominator of a history is the gross scale
      ``max(|E_in|, |E_boundary|, |E_stored|, 1e-12)``: in a pure cooldown ``E_in`` is
      about 0 and ``E_boundary + E_stored`` is a difference of two large numbers, so the
      net sums alone would divide noise by noise. For a repeating orbit ``E_stored`` is
      about 0 and the value equals the R24 form. The trapezoid rule is second order like
      the kept BDF2 scheme, so a correct solve gives an imbalance well below the 1e-3
      threshold at the kept step sizes.
    - Time means are trapezoid means over the output times (the steps are not uniform:
      the solver lands on every load breakpoint).
    - ``max_rate`` (R14): the largest ``|dT| / dt`` between consecutive output times, in
      kelvin (= deg C) per minute.

Functions: link_flows, boundary_inflow, steady_imbalance, series_imbalance, time_mean,
max_rate, mount_stats.

Satisfies: spec 5.7 rate of change, 5.14 rule E1, notes R14, R24.
"""

import numpy as np

from ..network import compile_network, link_conductances
from ..types import SIGMA_W_PER_M2_K4, BoolArray, FloatArray, Network

SECONDS_PER_MINUTE: float = 60.0
_RATIO_CLIP = 1.0e30  # ratio clip of the soft power limit, as ``network._limited``


def link_flows(
    net: Network, temps_k: FloatArray, states: BoolArray
) -> tuple[FloatArray, FloatArray]:
    """Flow a to b of every conductor and radiation link at every time.

    Inputs: net (Network); temps_k (FloatArray, (T, N)); states (BoolArray, (T, K)).
    Outputs: (conductors (FloatArray, (T, L)), radiation (FloatArray, (T, R))), W.
    Notes: conductor flows are ``q_lin (1 + r^8)^(-1/8)`` with ``q_lin = g (T_a - T_b)``
    and ``r = min(|q_lin| / q_max, 1e30)``, all rows of one switch state at once.
    """
    cn = compile_network(net)
    temps = np.atleast_2d(np.asarray(temps_k, dtype=np.float64))  # (T, N)
    sw = np.asarray(states, dtype=np.bool_).reshape(temps.shape[0], -1)  # (T, K)
    q_c = np.zeros((temps.shape[0], len(net.conductors)), dtype=np.float64)  # (T, L)
    for combo in np.unique(sw, axis=0):  # np.ndarray[bool, (K,)] per distinct state
        rows = np.flatnonzero(np.all(sw == combo, axis=1))  # (T_c,)
        g, q_max = link_conductances(cn, tuple(bool(x) for x in combo))
        sub = temps[rows]  # np.ndarray[float64, (T_c, N)]
        q_lin = g[None, :] * (sub[:, cn.cond_a] - sub[:, cn.cond_b])  # (T_c, L)
        ratio = np.minimum(np.abs(q_lin) / q_max[None, :], _RATIO_CLIP)  # (T_c, L)
        q_c[rows] = q_lin * (1.0 + ratio**8) ** (-0.125)
    q_r: FloatArray = (
        SIGMA_W_PER_M2_K4 * cn.rad_af[None, :] * (temps[:, cn.rad_a] ** 4 - temps[:, cn.rad_b] ** 4)
    )  # np.ndarray[float64, (T, R)]
    return q_c, q_r


def boundary_inflow(net: Network, q_c: FloatArray, q_r: FloatArray) -> FloatArray:
    """Net flow into all boundary nodes at every time.

    Inputs: net; q_c (FloatArray, (T, L)); q_r (FloatArray, (T, R)) from ``link_flows``.
    Outputs: FloatArray, (T,), W.
    """
    boundary = {n.name for n in net.nodes if n.boundary}
    sign_c = np.array(
        [(c.node_b in boundary) - (c.node_a in boundary) for c in net.conductors], dtype=np.float64
    )  # np.ndarray[float64, (L,)]
    sign_r = np.array(
        [(r.node_b in boundary) - (r.node_a in boundary) for r in net.rad_links], dtype=np.float64
    )  # np.ndarray[float64, (R,)]
    out: FloatArray = q_c @ sign_c + q_r @ sign_r
    return out


def _diffusion_mask(net: Network) -> FloatArray:
    """1.0 for diffusion nodes, else 0.0. Inputs: net. Outputs: FloatArray, (N,)."""
    return np.array([0.0 if n.boundary else 1.0 for n in net.nodes], dtype=np.float64)


def _relative(p_in: float, p_out: float) -> float:
    """R24 relative difference. Inputs: p_in, p_out (float). Outputs: float."""
    return abs(p_in - p_out) / max(abs(p_in), abs(p_out), 1e-12)


def steady_imbalance(
    net: Network, temps_k: FloatArray, loads_w: FloatArray, states: tuple[bool, ...]
) -> float:
    """E1 of a steady state. Inputs: net; temps_k (FloatArray, (N,)); loads_w (FloatArray,
    (N,)); states (switch states). Outputs: float, relative imbalance.
    """
    sw = np.array([states], dtype=np.bool_).reshape(1, len(states))  # (1, K)
    q_c, q_r = link_flows(net, temps_k[None, :], sw)
    p_out = float(boundary_inflow(net, q_c, q_r)[0])
    p_in = float(np.sum(loads_w * _diffusion_mask(net)))
    return _relative(p_in, p_out)


def _trapz(values: FloatArray, t_s: FloatArray) -> float:
    """Trapezoid integral. Inputs: values (FloatArray, (T,)); t_s (FloatArray, (T,))."""
    return float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(t_s)))


def series_imbalance(
    net: Network,
    t_s: FloatArray,
    temps_k: FloatArray,
    loads_w: FloatArray,
    q_c: FloatArray,
    q_r: FloatArray,
) -> float:
    """E1 of a history (see module notes).

    Inputs: net; t_s (FloatArray, (T,)); temps_k (FloatArray, (T, N)); loads_w
        (FloatArray, (T, N)): loads at the output times; q_c, q_r: ``link_flows``.
    Outputs: float, relative imbalance ``|E_in - E_boundary - E_stored|`` over the gross
        scale ``max(|E_in|, |E_boundary|, |E_stored|, 1e-12)`` (module notes).
    """
    mask = _diffusion_mask(net)  # np.ndarray[float64, (N,)]
    cap = np.array([n.capacitance_j_per_k for n in net.nodes], dtype=np.float64) * mask
    e_in = _trapz(loads_w @ mask, t_s)
    stored = float(cap @ (temps_k[-1] - temps_k[0]))
    e_boundary = _trapz(boundary_inflow(net, q_c, q_r), t_s)
    scale = max(abs(e_in), abs(e_boundary), abs(stored), 1e-12)
    return abs(e_in - e_boundary - stored) / scale


def time_mean(t_s: FloatArray, values: FloatArray) -> FloatArray:
    """Trapezoid time mean of every column. Inputs: t_s (FloatArray, (T,)); values
    (FloatArray, (T, N)). Outputs: FloatArray, (N,).
    """
    span = float(t_s[-1] - t_s[0])
    if span <= 0.0:
        out0: FloatArray = values[0].copy()
        return out0
    dt = np.diff(t_s)[:, None]  # np.ndarray[float64, (T - 1, 1)]
    out: FloatArray = np.sum(0.5 * (values[1:] + values[:-1]) * dt, axis=0) / span
    return out


def max_rate(t_s: FloatArray, temps_k: FloatArray) -> FloatArray:
    """Largest ``|dT| / dt`` of every node (R14).

    Inputs: t_s (FloatArray, (T,)); temps_k (FloatArray, (T, N)).
    Outputs: FloatArray, (N,), K per minute; zeros for fewer than two times.
    """
    if t_s.size < 2:
        return np.zeros(temps_k.shape[1], dtype=np.float64)
    rate = np.abs(np.diff(temps_k, axis=0)) / np.diff(t_s)[:, None]  # (T - 1, N)
    out: FloatArray = np.max(rate, axis=0) * SECONDS_PER_MINUTE
    return out


def mount_stats(
    t_s: FloatArray, q_c: FloatArray, mount_index: int | None
) -> tuple[float, float] | None:
    """Time mean and largest value of the mount flow (positive payload to environment).

    Inputs: t_s (FloatArray, (T,)); q_c (FloatArray, (T, L)); mount_index (int | None).
    Outputs: (mean, max) in W, or None without a mount.
    """
    if mount_index is None:
        return None
    q = q_c[:, mount_index : mount_index + 1]  # np.ndarray[float64, (T, 1)]
    return float(time_mean(t_s, q)[0]), float(np.max(q))
