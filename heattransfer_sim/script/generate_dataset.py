"""Generate training/validation data for the PCB thin-plate PINO.

Randomly samples board cases (size, chip layout/power, ambient temperature,
airflow), solves each with the finite-difference reference solver, and stores
everything in HDF5 files under heattransfer_sim/data/.

HDF5 schema (per file):
    invar  : float32 (N, 4, GRID_N, GRID_N)  normalized [q'', h, lx, ly]
    outvar : float32 (N, 1, GRID_N, GRID_N)  normalized theta = (T - T_amb)/THETA_REF
    params : float32 (N, 6)  physical scalars [lx, ly, thickness, k_eff, h, t_ambient]
    attrs  : normalization constants (q_ref, h_ref, l_ref, theta_ref)

Usage (inside the physicsnemo container, from /workspace):
    python heattransfer_sim/script/generate_dataset.py --n-train 512 --n-val 64
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

from heat_solver import (
    GRID_N,
    H_REF,
    L_REF,
    Q_REF,
    THETA_REF,
    BoardCase,
    build_input_channels,
    power_density_map,
    solve_theta_radiative,
)

# sampling ranges for the four user-facing simulation parameters
LX_RANGE = (0.08, 0.25)      # board size [m]
POWER_RANGE = (1.0, 30.0)    # total board power [W]
TAMB_RANGE = (15.0, 45.0)    # ambient temperature [degC]
AIRFLOW_RANGE = (0.0, 5.0)   # air speed [m/s]
N_CHIPS_RANGE = (1, 4)
CHIP_SIZE_RANGE = (0.01, 0.05)  # chip footprint edge [m]


def sample_case(rng: np.random.Generator) -> BoardCase:
    lx = rng.uniform(*LX_RANGE)
    ly = rng.uniform(*LX_RANGE)
    total_power = rng.uniform(*POWER_RANGE)
    n_chips = rng.integers(N_CHIPS_RANGE[0], N_CHIPS_RANGE[1] + 1)
    weights = rng.dirichlet(np.ones(n_chips))
    chips = []
    for w in weights:
        cw = min(rng.uniform(*CHIP_SIZE_RANGE), 0.6 * lx)
        ch = min(rng.uniform(*CHIP_SIZE_RANGE), 0.6 * ly)
        chips.append(
            {
                # keep the chip fully on the board
                "cx": rng.uniform(0.5 * cw / lx, 1.0 - 0.5 * cw / lx),
                "cy": rng.uniform(0.5 * ch / ly, 1.0 - 0.5 * ch / ly),
                "w": cw,
                "h": ch,
                "power": float(w * total_power),
            }
        )
    return BoardCase(
        lx=lx,
        ly=ly,
        t_ambient=rng.uniform(*TAMB_RANGE),
        airflow=rng.uniform(*AIRFLOW_RANGE),
        chips=chips,
    )


def generate(n_samples: int, path: Path, seed: int):
    rng = np.random.default_rng(seed)
    invar = np.empty((n_samples, 4, GRID_N, GRID_N), dtype=np.float32)
    outvar = np.empty((n_samples, 1, GRID_N, GRID_N), dtype=np.float32)
    params = np.empty((n_samples, 6), dtype=np.float32)

    for i in range(n_samples):
        case = sample_case(rng)
        q = power_density_map(case, GRID_N)
        theta, h_map = solve_theta_radiative(case, q)
        chans, h_mean = build_input_channels(case, q, h_map)
        invar[i] = chans
        outvar[i, 0] = (theta / THETA_REF).astype(np.float32)
        params[i] = [case.lx, case.ly, case.thickness, case.k_eff, h_mean, case.t_ambient]
        if (i + 1) % 25 == 0 or i == n_samples - 1:
            print(f"  {path.name}: {i + 1}/{n_samples} solved "
                  f"(last case max dT = {theta.max():.1f} K)")

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("invar", data=invar)
        f.create_dataset("outvar", data=outvar)
        f.create_dataset("params", data=params)
        f.attrs.update(
            {"q_ref": Q_REF, "h_ref": H_REF, "l_ref": L_REF, "theta_ref": THETA_REF}
        )
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, default=512)
    parser.add_argument("--n-val", type=int, default=64)
    parser.add_argument("--outdir", type=str, default="heattransfer_sim/data")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    generate(args.n_train, outdir / "train.hdf5", seed=args.seed)
    generate(args.n_val, outdir / "validation.hdf5", seed=args.seed + 1)


if __name__ == "__main__":
    main()
