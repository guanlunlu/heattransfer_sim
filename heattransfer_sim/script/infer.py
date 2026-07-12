"""Run the trained PINO on one operating point and export the results.

You give the four simulation parameters (board size, heating power, ambient
temperature, airflow speed) plus a chip layout (inline or from the JSON that
generate_pcb_cad.py wrote), and get the full temperature field in one forward
pass. Exports per case into heattransfer_sim/results/<case-name>/:

    temperature.png   heatmap in degC with physical axes
    temperature.npz   T [degC], theta [K], q'' [W/m^2], x/y coordinates [m]
    temperature.csv   flat table (x, y, T) for spreadsheets
    temperature.vtk   legacy VTK structured points (open in ParaView)
    case.json         input parameters + summary (max T, hotspot location)

Usage (inside the physicsnemo container, from /workspace):
    python heattransfer_sim/script/infer.py --name demo \
        --lx 0.15 --ly 0.15 --power 10.0 --tamb 25.0 --airflow 1.0 \
        --layout heattransfer_sim/cad/pcb_layout.json
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from physicsnemo.models.fno import FNO

try:  # physicsnemo >= 25.08 layout
    from physicsnemo.utils.checkpoint import load_checkpoint
except ImportError:  # 25.06 container (physicsnemo 1.1.0)
    from physicsnemo.launch.utils import load_checkpoint

from heat_solver import (
    GRID_N,
    THETA_REF,
    BoardCase,
    build_input_channels,
    power_density_map,
    solve_theta_radiative,
    total_h_map,
)


def build_case(args):
    if args.layout:
        with open(args.layout) as f:
            layout = json.load(f)
        chips = layout["chips"]
    else:
        # single centered chip covering ~4% of the board
        chips = [{"cx": 0.5, "cy": 0.5, "w": 0.2 * args.lx, "h": 0.2 * args.ly, "power": 1.0}]
    # rescale chip powers so they sum to the requested total power
    total = sum(c["power"] for c in chips)
    for c in chips:
        c["power"] *= args.power / total
    return BoardCase(
        lx=args.lx, ly=args.ly, t_ambient=args.tamb, airflow=args.airflow,
        emissivity=args.emissivity, chips=chips,
    )


def write_legacy_vtk(path, temp, case):
    """ASCII legacy VTK STRUCTURED_POINTS file, readable by ParaView."""
    n = temp.shape[0]
    with open(path, "w") as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("PCB temperature field [degC]\nASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")
        f.write(f"DIMENSIONS {n} {n} 1\n")
        f.write("ORIGIN 0 0 0\n")
        f.write(f"SPACING {case.lx / (n - 1):.6e} {case.ly / (n - 1):.6e} 1\n")
        f.write(f"POINT_DATA {n * n}\n")
        f.write("SCALARS temperature float 1\nLOOKUP_TABLE default\n")
        np.savetxt(f, temp.ravel()[:, None], fmt="%.4f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", type=str, default="case")
    parser.add_argument("--lx", type=float, default=0.15, help="board size x [m]")
    parser.add_argument("--ly", type=float, default=0.15, help="board size y [m]")
    parser.add_argument("--power", type=float, default=10.0, help="total power [W]")
    parser.add_argument("--tamb", type=float, default=25.0, help="ambient temperature [degC]")
    parser.add_argument("--airflow", type=float, default=1.0, help="air speed [m/s]")
    parser.add_argument("--emissivity", type=float, default=0.9,
                        help="surface emissivity for radiation (0 disables)")
    parser.add_argument("--layout", type=str, default="", help="pcb_layout.json from CAD script")
    parser.add_argument("--checkpoint-dir", type=str, default="heattransfer_sim/outputs/checkpoints")
    parser.add_argument("--outdir", type=str, default="heattransfer_sim/results")
    parser.add_argument("--compare-fd", action="store_true",
                        help="also run the FD reference solver and report the error")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case = build_case(args)
    q = power_density_map(case, GRID_N)

    model = FNO(
        in_channels=4, out_channels=1, decoder_layers=1, decoder_layer_size=32,
        dimension=2, latent_channels=32, num_fno_layers=4, num_fno_modes=16, padding=9,
    ).to(device)
    load_checkpoint(args.checkpoint_dir, models=model, device=device)
    model.eval()

    # radiation h_rad depends on the (unknown) temperature -> short Picard
    # fixed-point iteration through the network, mirroring the FD ground truth
    h_map = total_h_map(case, np.zeros_like(q))
    with torch.no_grad():
        for _ in range(3):
            chans, h = build_input_channels(case, q, h_map)
            invar = torch.from_numpy(chans).unsqueeze(0).to(device)
            theta = model(invar)[0, 0].cpu().numpy() * THETA_REF
            h_map = total_h_map(case, theta)
    temp = case.t_ambient + theta

    outdir = Path(args.outdir) / args.name
    outdir.mkdir(parents=True, exist_ok=True)

    x = np.linspace(0.0, case.lx, GRID_N)
    y = np.linspace(0.0, case.ly, GRID_N)

    # --- PNG heatmap ---
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(
        temp, origin="lower", extent=[0, case.lx * 1e3, 0, case.ly * 1e3], cmap="inferno"
    )
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(
        f"P={args.power:.1f} W, T_amb={case.t_ambient:.0f} degC, "
        f"U={case.airflow:.1f} m/s (mean h={h:.1f} W/m2K incl. radiation)"
    )
    plt.colorbar(im, ax=ax, label="T [degC]")
    fig.savefig(outdir / "temperature.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- optional FD reference comparison ---
    theta_fd = None
    if args.compare_fd:
        theta_fd, _ = solve_theta_radiative(case, q)
        temp_fd = case.t_ambient + theta_fd
        err = np.abs(temp - temp_fd)
        fig, axes = plt.subplots(1, 3, figsize=(19, 5))
        extent = [0, case.lx * 1e3, 0, case.ly * 1e3]
        for a, img, title, kw in [
            (axes[0], temp, "PINO T [degC]", dict(vmin=temp_fd.min(), vmax=temp_fd.max())),
            (axes[1], temp_fd, "FD reference T [degC]", dict(vmin=temp_fd.min(), vmax=temp_fd.max())),
            (axes[2], err, "abs error [K]", {}),
        ]:
            im = a.imshow(img, origin="lower", extent=extent, cmap="inferno", **kw)
            a.set_xlabel("x [mm]")
            a.set_ylabel("y [mm]")
            a.set_title(title)
            plt.colorbar(im, ax=a)
        fig.savefig(outdir / "comparison_fd.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # --- raw arrays / table / VTK ---
    arrays = dict(temperature=temp, theta=theta, q=q, x=x, y=y)
    if theta_fd is not None:
        arrays["theta_fd"] = theta_fd
    np.savez(outdir / "temperature.npz", **arrays)
    xx, yy = np.meshgrid(x, y)
    np.savetxt(
        outdir / "temperature.csv",
        np.column_stack([xx.ravel(), yy.ravel(), temp.ravel()]),
        delimiter=",", header="x_m,y_m,T_degC", comments="",
    )
    write_legacy_vtk(outdir / "temperature.vtk", temp, case)

    # --- summary ---
    jmax, imax = np.unravel_index(np.argmax(temp), temp.shape)
    summary = {
        "inputs": {
            "lx_m": case.lx, "ly_m": case.ly, "total_power_W": args.power,
            "t_ambient_degC": case.t_ambient, "airflow_m_s": case.airflow,
            "emissivity": case.emissivity, "h_mean_W_m2K": h, "chips": case.chips,
        },
        "results": {
            "max_T_degC": float(temp.max()),
            "max_dT_K": float(theta.max()),
            "hotspot_xy_m": [float(x[imax]), float(y[jmax])],
            "mean_T_degC": float(temp.mean()),
        },
    }
    if theta_fd is not None:
        summary["results"]["fd_max_abs_error_K"] = float(np.abs(theta - theta_fd).max())
        summary["results"]["fd_max_T_degC"] = float(case.t_ambient + theta_fd.max())
    with open(outdir / "case.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary["results"], indent=2))
    print(f"Outputs written to {outdir}/")


if __name__ == "__main__":
    main()
