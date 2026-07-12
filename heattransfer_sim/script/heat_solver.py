"""Shared physics for the thin-plate PCB thermal model.

Model: 2-D steady heat spreading in a thin plate with convective + radiative
cooling on both faces (classic "fin equation" form), solved for the
temperature rise theta = T - T_ambient:

    k_eff * t * laplacian(theta) - 2 * h(x, y) * theta + q'' = 0

    k_eff   : effective in-plane conductivity of the PCB [W/(m K)]
    t       : board thickness [m]
    h(x, y) : total heat-transfer coefficient [W/(m^2 K)]
              = h_conv (flat-plate correlation from the airflow speed)
              + h_rad  (surface radiation, linearized at the local temperature:
                        h_rad = eps * sigma * (Ts + Ta) * (Ts^2 + Ta^2))
    q''     : dissipated power density map [W/m^2]

h_rad depends on the (unknown) local temperature, so the solve is a short
Picard fixed-point iteration: solve -> update h_rad map -> solve again
(2-3 iterations converge). The network sees the converged h map as an input
channel, so at inference the same iteration runs through the network itself.

The ambient temperature enters only through the radiation linearization in
the h channel; it is not a direct network input. The output is still
T(x, y) = T_ambient + theta(x, y).

Boundary condition: adiabatic board edges (zero normal gradient).

Normalization constants used across dataset generation, training and
inference are defined here so all scripts stay consistent.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

# --- air properties (at ~300 K) ---
NU_AIR = 1.6e-5     # kinematic viscosity [m^2/s]
K_AIR = 0.026      # thermal conductivity [W/(m K)]
PR_AIR = 0.71       # Prandtl number
H_NATURAL = 5.0    # natural-convection floor [W/(m^2 K)] when airflow ~ 0

SIGMA_SB = 5.670e-8  # Stefan-Boltzmann constant [W/(m^2 K^4)]

# --- normalization references (stored in dataset attrs as well) ---
L_REF = 0.3        # board size scale [m]
Q_REF = 2.0e4      # power density scale [W/m^2]
H_REF = 100.0      # convection coefficient scale [W/(m^2 K)]
THETA_REF = 50.0   # temperature-rise scale [K]

GRID_N = 128       # training grid resolution (GRID_N x GRID_N)


@dataclass
class BoardCase:
    """One simulation case: board geometry + operating conditions."""

    lx: float = 0.15          # board size x [m]
    ly: float = 0.15          # board size y [m]
    thickness: float = 0.0016  # board thickness [m]
    k_eff: float = 15.0       # effective in-plane conductivity [W/(m K)]
    t_ambient: float = 25.0   # ambient temperature [degC]
    airflow: float = 1.0      # ambient air speed [m/s]
    emissivity: float = 0.9   # board surface emissivity (0 disables radiation)
    # chips: list of dicts {cx, cy, w, h, power} (cx, cy normalized to [0,1])
    chips: list = field(default_factory=list)


def convection_coefficient(airflow, plate_length):
    """Average flat-plate h [W/(m^2 K)] from air speed via Nu correlations.

    Laminar (Re < 5e5): Nu = 0.664 Re^0.5 Pr^(1/3)
    Mixed/turbulent:    Nu = (0.037 Re^0.8 - 871) Pr^(1/3)
    Floored at H_NATURAL so zero-flow cases still cool by natural convection.
    """
    re = max(airflow, 0.0) * plate_length / NU_AIR
    if re < 1.0:
        return H_NATURAL
    if re < 5.0e5:
        nu = 0.664 * re**0.5 * PR_AIR ** (1.0 / 3.0)
    else:
        nu = (0.037 * re**0.8 - 871.0) * PR_AIR ** (1.0 / 3.0)
    return max(nu * K_AIR / plate_length, H_NATURAL)


def radiation_coefficient(theta, t_ambient, emissivity):
    """Linearized radiative h [W/(m^2 K)] at the local surface temperature.

    q_rad = eps*sigma*(Ts^4 - Ta^4) = h_rad * (Ts - Ta) with
    h_rad = eps*sigma*(Ts + Ta)*(Ts^2 + Ta^2). Works elementwise, so `theta`
    may be a scalar or the full temperature-rise map [K].
    """
    ta = t_ambient + 273.15
    ts = np.maximum(theta, 0.0) + ta
    return emissivity * SIGMA_SB * (ts + ta) * (ts**2 + ta**2)


def total_h_map(case: "BoardCase", theta):
    """Convective + linearized radiative h map for a given temperature rise."""
    h_conv = convection_coefficient(case.airflow, case.lx)
    return h_conv + radiation_coefficient(theta, case.t_ambient, case.emissivity)


def power_density_map(case: BoardCase, n: int = GRID_N):
    """Rasterize chip powers into a q'' map [W/m^2] on an n x n grid."""
    q = np.zeros((n, n), dtype=np.float64)
    x = np.linspace(0.0, case.lx, n)
    y = np.linspace(0.0, case.ly, n)
    for c in case.chips:
        x0, x1 = c["cx"] * case.lx - c["w"] / 2, c["cx"] * case.lx + c["w"] / 2
        y0, y1 = c["cy"] * case.ly - c["h"] / 2, c["cy"] * case.ly + c["h"] / 2
        ix = (x >= x0) & (x <= x1)
        iy = (y >= y0) & (y <= y1)
        n_cells = int(iy.sum()) * int(ix.sum())
        if n_cells == 0:
            continue
        cell_area = (case.lx / (n - 1)) * (case.ly / (n - 1))
        # deposit exact chip power over the covered cells
        q[np.ix_(iy, ix)] += c["power"] / (n_cells * cell_area)
    return q  # indexed [j (y), i (x)]

def solve_theta(case: BoardCase, q: np.ndarray, h=None):
    """Finite-difference solve of the thin-plate equation for a given h.

    `h` may be a scalar or an (n, n) map [W/(m^2 K)]; defaults to pure
    convection. Returns theta [K] on the same n x n grid as q.
    Adiabatic (mirror) edges.
    """
    n = q.shape[0]
    if h is None:
        h = convection_coefficient(case.airflow, case.lx)
    h_map = np.broadcast_to(np.asarray(h, dtype=np.float64), (n, n))
    dx = case.lx / (n - 1)
    dy = case.ly / (n - 1)
    kt = case.k_eff * case.thickness

    ax = kt / dx**2
    ay = kt / dy**2

    idx = np.arange(n * n).reshape(n, n)  # [j, i]
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r)
        cols.append(c)
        vals.append(v)

    for j in range(n):
        for i in range(n):
            r = idx[j, i]
            add(r, r, -2.0 * ax - 2.0 * ay - 2.0 * h_map[j, i])
            # mirror ghost nodes at edges -> double the interior neighbor
            add(r, idx[j, i - 1] if i > 0 else idx[j, i + 1], ax)
            add(r, idx[j, i + 1] if i < n - 1 else idx[j, i - 1], ax)
            add(r, idx[j - 1, i] if j > 0 else idx[j + 1, i], ay)
            add(r, idx[j + 1, i] if j < n - 1 else idx[j - 1, i], ay)

    a_mat = sparse.coo_matrix((vals, (rows, cols)), shape=(n * n, n * n)).tocsr()
    theta = spsolve(a_mat, -q.ravel())
    return theta.reshape(n, n)


def solve_theta_radiative(case: BoardCase, q: np.ndarray, n_iter: int = 3):
    """Ground-truth solve including radiation via Picard iteration.

    Alternates FD solves with updates of the linearized radiative h map.
    Returns (theta [K], converged h map [W/(m^2 K)]).
    """
    h_map = total_h_map(case, 0.0) * np.ones_like(q)
    theta = solve_theta(case, q, h_map)
    for _ in range(n_iter - 1):
        h_map = total_h_map(case, theta)
        theta = solve_theta(case, q, h_map)
    return theta, total_h_map(case, theta)


def build_input_channels(case: BoardCase, q: np.ndarray, h_map=None):
    """Stack the normalized FNO input channels: [q'', h(x,y), lx, ly].

    `h_map` is the total (convective + linearized radiative) coefficient; it
    defaults to pure convection when not provided. Ambient temperature enters
    only through the radiation part of h_map (see module docstring).
    """
    n = q.shape[0]
    if h_map is None:
        h_map = convection_coefficient(case.airflow, case.lx)
    h_map = np.broadcast_to(np.asarray(h_map, dtype=np.float64), (n, n))
    chans = np.stack(
        [
            q / Q_REF,
            h_map / H_REF,
            np.full((n, n), case.lx / L_REF),
            np.full((n, n), case.ly / L_REF),
        ]
    ).astype(np.float32)
    return chans, float(h_map.mean())
